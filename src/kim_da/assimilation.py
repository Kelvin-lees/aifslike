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
    if not observations:
        return torch.zeros((), device=states.device, dtype=states.dtype)
    total = torch.zeros((), device=states.device, dtype=states.dtype)
    for obs in observations:
        hx = obs_operator.observe(states[:, obs.time_index], obs.instrument, obs.points_yx)
        residual = (hx - obs.values) / obs.error_std
        total = total + 0.5 * torch.mean(residual**2)
    return total / len(observations)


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

    model.eval()
    xb0 = background_history[:, -1].detach()
    x0 = xb0.clone().requires_grad_(True)
    fixed_previous = background_history[:, :-1].detach()
    obs_operator = DifferentiableRadianceOperator()
    optimizer = torch.optim.LBFGS([x0], lr=lr, max_iter=1, line_search_fn="strong_wolfe")
    history: list[float] = []

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        initial_history = torch.cat([fixed_previous, x0[:, None]], dim=1)
        forecast = model.differentiable_rollout(initial_history, window_steps)
        states = torch.cat([x0[:, None], forecast], dim=1)
        cost = background_cost(x0, xb0, background_std) + observation_cost(states, observations, obs_operator)
        cost.backward()
        return cost

    for _ in range(outer_steps):
        cost = optimizer.step(closure)
        history.append(float(cost.detach().cpu()))
    return x0.detach(), history
