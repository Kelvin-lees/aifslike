from __future__ import annotations

from dataclasses import dataclass

import torch

from .model import RealRegionalAIFS
from .radiance import PressureLevelRadianceOperator, RealSatelliteChannelSet


@dataclass
class RealRadianceBatch:
    time_index: int
    channel_set: RealSatelliteChannelSet
    latlon: torch.Tensor
    values: torch.Tensor
    error_std: torch.Tensor


def real_observation_cost(
    states: torch.Tensor,
    observations: list[RealRadianceBatch],
    operator: PressureLevelRadianceOperator,
) -> torch.Tensor:
    total = torch.zeros((), device=states.device, dtype=states.dtype)
    if not observations:
        return total
    for obs in observations:
        hx = operator.observe_points(states[:, obs.time_index], obs.channel_set, obs.latlon)
        err = obs.error_std.to(device=states.device, dtype=states.dtype).view(1, -1, 1).clamp_min(1e-6)
        total = total + 0.5 * torch.mean(((hx - obs.values) / err) ** 2)
    return total / len(observations)


def real_fourdvar_optimize(
    model: RealRegionalAIFS,
    background_history: torch.Tensor,
    boundaries: torch.Tensor | None,
    observations: list[RealRadianceBatch],
    radiance_operator: PressureLevelRadianceOperator,
    background_std: torch.Tensor,
    outer_steps: int = 60,
    lr: float = 0.08,
) -> tuple[torch.Tensor, list[float]]:
    xb0 = background_history[:, -1].detach()
    x0 = xb0.clone().requires_grad_(True)
    fixed_previous = background_history[:, :-1].detach()
    optimizer = torch.optim.LBFGS([x0], lr=lr, max_iter=1, line_search_fn="strong_wolfe")
    costs: list[float] = []
    window_steps = max((obs.time_index for obs in observations), default=0)
    bstd = background_std.to(device=xb0.device, dtype=xb0.dtype)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        initial_history = torch.cat([fixed_previous, x0[:, None]], dim=1)
        forecast = model.differentiable_rollout(initial_history, window_steps, boundaries=boundaries)
        states = torch.cat([x0[:, None], forecast], dim=1)
        jb = 0.5 * torch.mean(((x0 - xb0) / bstd.clamp_min(1e-6)) ** 2)
        jo = real_observation_cost(states, observations, radiance_operator)
        cost = jb + jo
        cost.backward()
        return cost

    for _ in range(outer_steps):
        cost = optimizer.step(closure)
        costs.append(float(cost.detach().cpu()))
    return x0.detach(), costs

