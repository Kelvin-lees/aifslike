from __future__ import annotations

from dataclasses import dataclass

import torch

from .obs import DifferentiableRadianceOperator, SatelliteInstrument
from .regional_aifs import RegionalAIFS


@dataclass
class ObservationBatch:
    time_index: int
    instrument: SatelliteInstrument
    points_yx: torch.Tensor
    values: torch.Tensor
    error_std: float


def background_cost(x0: torch.Tensor, xb: torch.Tensor, background_std: float) -> torch.Tensor:
    residual = (x0 - xb) / background_std
    return 0.5 * torch.mean(residual**2)


def observation_cost(
    states: torch.Tensor,
    observations: list[ObservationBatch],
    obs_operator: DifferentiableRadianceOperator,
) -> torch.Tensor:
    total = torch.zeros((), device=states.device, dtype=states.dtype)
    count = 0
    for obs in observations:
        if not 0 <= obs.time_index < states.shape[1]:
            raise ValueError(f"Observation time_index={obs.time_index} is outside the state window.")
        hx = obs_operator.observe(states[:, obs.time_index], obs.instrument, obs.points_yx)
        residual = (hx - obs.values) / obs.error_std
        total = total + 0.5 * torch.sum(residual**2)
        count += residual.numel()
    return total / max(count, 1)


def fourdvar_optimize(
    model: RegionalAIFS,
    background_history: torch.Tensor,
    observations: list[ObservationBatch],
    window_steps: int,
    background_std: float = 0.6,
    outer_steps: int = 80,
    lr: float = 0.1,
) -> tuple[torch.Tensor, list[float]]:
    """Optimize the initial state with PyTorch autograd 4D-Var."""

    was_training = model.training
    parameter_flags = [parameter.requires_grad for parameter in model.parameters()]
    model.eval()
    model.requires_grad_(False)
    xb0 = background_history[:, -1].detach()
    control = torch.zeros_like(xb0, requires_grad=True)
    fixed_previous = background_history[:, :-1].detach()
    obs_operator = DifferentiableRadianceOperator()
    optimizer = torch.optim.LBFGS([control], lr=lr, max_iter=1, line_search_fn="strong_wolfe")
    history: list[float] = []

    def objective() -> torch.Tensor:
        x0 = xb0 + control
        initial_history = torch.cat([fixed_previous, x0[:, None]], dim=1)
        forecast = model.differentiable_rollout(initial_history, window_steps)
        states = torch.cat([x0[:, None], forecast], dim=1)
        return background_cost(x0, xb0, background_std) + observation_cost(states, observations, obs_operator)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        cost = objective()
        cost.backward()
        return cost

    try:
        with torch.no_grad():
            history.append(float(objective().cpu()))
        for _ in range(outer_steps):
            optimizer.step(closure)
            with torch.no_grad():
                history.append(float(objective().cpu()))
        analysis = xb0 + control.detach()
    finally:
        for parameter, requires_grad in zip(model.parameters(), parameter_flags):
            parameter.requires_grad_(requires_grad)
            parameter.grad = None
        model.train(was_training)
    return analysis, history
