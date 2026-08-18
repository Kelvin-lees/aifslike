from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from .background_error import BackgroundErrorTransform
from .factory import RealAIFSModel
from .radiance import PressureLevelRadianceOperator, RealSatelliteChannelSet


@dataclass
class RealRadianceBatch:
    time_index: int
    channel_set: RealSatelliteChannelSet
    latlon: torch.Tensor
    values: torch.Tensor
    error_std: torch.Tensor


@dataclass(frozen=True)
class FourDVarCost:
    total: torch.Tensor
    background: torch.Tensor
    observation: torch.Tensor


@dataclass(frozen=True)
class FourDVarOptimizationResult:
    analysis: torch.Tensor
    control: torch.Tensor
    costs: list[float]


def _validate_observation(obs: RealRadianceBatch, states: torch.Tensor) -> None:
    if not 0 <= obs.time_index < states.shape[1]:
        raise ValueError(
            f"Observation time_index={obs.time_index} is outside the state window "
            f"[0, {states.shape[1] - 1}]."
        )
    if obs.latlon.ndim != 2 or obs.latlon.shape[1] != 2:
        raise ValueError("Observation latlon must have shape [points, 2].")
    expected = (states.shape[0], len(obs.channel_set.channels), obs.latlon.shape[0])
    if tuple(obs.values.shape) != expected:
        raise ValueError(f"Observation values must have shape {expected}, got {tuple(obs.values.shape)}.")
    if obs.error_std.numel() != len(obs.channel_set.channels):
        raise ValueError("Observation error_std must contain one value per channel.")
    if not torch.isfinite(obs.values).all():
        raise ValueError("Observation values contain non-finite entries.")
    if not torch.isfinite(obs.error_std).all() or torch.any(obs.error_std <= 0):
        raise ValueError("Observation error_std must be finite and strictly positive.")


def real_observation_cost(
    states: torch.Tensor,
    observations: list[RealRadianceBatch],
    operator: PressureLevelRadianceOperator,
    reduction: Literal["mean", "sum"] = "mean",
) -> torch.Tensor:
    """Return the scalar-observation cost with an explicit reduction.

    ``sum`` is the conventional Bayesian 4D-Var objective. ``mean`` is retained
    for backwards compatibility and for scale-independent diagnostics.
    """
    if reduction not in {"mean", "sum"}:
        raise ValueError("reduction must be 'mean' or 'sum'.")
    total = torch.zeros((), device=states.device, dtype=states.dtype)
    count = 0
    for obs in observations:
        _validate_observation(obs, states)
        hx = operator.observe_points(states[:, obs.time_index], obs.channel_set, obs.latlon)
        values = obs.values.to(device=states.device, dtype=states.dtype)
        err = obs.error_std.to(device=states.device, dtype=states.dtype).view(1, -1, 1)
        residual = (hx - values) / err
        total = total + 0.5 * torch.sum(residual**2)
        count += residual.numel()
    return total if reduction == "sum" else total / max(count, 1)


def real_fourdvar_cost(
    model: RealAIFSModel,
    control_state: torch.Tensor,
    background_state: torch.Tensor,
    fixed_previous: torch.Tensor,
    boundaries: torch.Tensor | None,
    observations: list[RealRadianceBatch],
    radiance_operator: PressureLevelRadianceOperator,
    background_std: torch.Tensor,
    control_mask: torch.Tensor | None = None,
    cost_reduction: Literal["mean", "sum"] = "mean",
    background_transform: BackgroundErrorTransform | None = None,
) -> tuple[torch.Tensor, FourDVarCost]:
    """Build the differentiable 4D-Var state trajectory and objective."""
    if control_mask is None:
        control_mask = torch.ones_like(control_state)
    masked_control = control_mask * control_state
    if background_transform is None:
        increment = masked_control
    else:
        increment = control_mask * background_transform(masked_control)
    x0 = background_state + increment
    window_steps = max((obs.time_index for obs in observations), default=0)
    if boundaries is not None:
        if boundaries.ndim != 5 or boundaries.shape[1] < window_steps:
            raise ValueError(
                f"boundaries must have shape [batch, >= {window_steps}, channels, ny, nx]."
            )
        boundaries = boundaries[:, :window_steps].detach()
    initial_history = torch.cat([fixed_previous, x0[:, None]], dim=1)
    forecast = model.differentiable_rollout(initial_history, window_steps, boundaries=boundaries)
    states = torch.cat([x0[:, None], forecast], dim=1)
    bstd = background_std.to(device=x0.device, dtype=x0.dtype).clamp_min(1e-6)
    if background_transform is None:
        normalized_increment = ((x0 - background_state) / bstd) ** 2
    else:
        normalized_increment = masked_control**2
    if cost_reduction == "sum":
        jb = 0.5 * torch.sum(normalized_increment)
    elif cost_reduction == "mean":
        jb = 0.5 * torch.mean(normalized_increment)
    else:
        raise ValueError("cost_reduction must be 'mean' or 'sum'.")
    jo = real_observation_cost(
        states,
        observations,
        radiance_operator,
        reduction=cost_reduction,
    )
    costs = FourDVarCost(total=jb + jo, background=jb, observation=jo)
    return states, costs


def _default_control_mask(model: RealAIFSModel, state: torch.Tensor) -> torch.Tensor:
    mask = torch.ones_like(state)
    if "sst" in model.spec.surface_variables:
        sst_idx = model.spec.upper_air_channels + model.spec.surface_variables.index("sst")
        mask[:, sst_idx] = 1.0 - model.land_sea_mask.to(device=state.device, dtype=state.dtype)
    return mask


def real_fourdvar_optimize_result(
    model: RealAIFSModel,
    background_history: torch.Tensor,
    boundaries: torch.Tensor | None,
    observations: list[RealRadianceBatch],
    radiance_operator: PressureLevelRadianceOperator,
    background_std: torch.Tensor,
    outer_steps: int = 60,
    lr: float = 0.08,
    control_mask: torch.Tensor | None = None,
    tolerance: float = 1e-7,
    cost_reduction: Literal["mean", "sum"] = "mean",
    background_transform: BackgroundErrorTransform | None = None,
) -> FourDVarOptimizationResult:
    """Optimize the initial normalized state through the frozen AIFS forecast model."""
    if background_history.ndim != 5:
        raise ValueError("background_history must have shape [batch, history, channels, ny, nx].")
    if outer_steps < 0:
        raise ValueError("outer_steps must be non-negative.")
    xb0 = background_history[:, -1].detach()
    fixed_previous = background_history[:, :-1].detach()
    mask = _default_control_mask(model, xb0) if control_mask is None else control_mask.to(xb0)
    if mask.shape != xb0.shape:
        raise ValueError(f"control_mask must have shape {tuple(xb0.shape)}, got {tuple(mask.shape)}.")
    control = torch.zeros_like(xb0, requires_grad=True)
    optimizer = torch.optim.LBFGS([control], lr=lr, max_iter=1, line_search_fn="strong_wolfe")
    costs: list[float] = []
    parameter_flags = [parameter.requires_grad for parameter in model.parameters()]
    was_training = model.training
    model.eval()
    model.requires_grad_(False)

    def objective() -> FourDVarCost:
        _, components = real_fourdvar_cost(
            model=model,
            control_state=control,
            background_state=xb0,
            fixed_previous=fixed_previous,
            boundaries=boundaries,
            observations=observations,
            radiance_operator=radiance_operator,
            background_std=background_std,
            control_mask=mask,
            cost_reduction=cost_reduction,
            background_transform=background_transform,
        )
        return components

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        components = objective()
        components.total.backward()
        return components.total

    try:
        with torch.no_grad():
            costs.append(float(objective().total.cpu()))
        for _ in range(outer_steps):
            optimizer.step(closure)
            with torch.no_grad():
                current = float(objective().total.cpu())
            costs.append(current)
            if abs(costs[-2] - costs[-1]) <= tolerance * max(1.0, abs(costs[-2])):
                break
        final_control = control.detach()
        if background_transform is None:
            increment = mask * final_control
        else:
            increment = mask * background_transform(mask * final_control)
        analysis = xb0 + increment
    finally:
        for parameter, requires_grad in zip(model.parameters(), parameter_flags):
            parameter.requires_grad_(requires_grad)
            parameter.grad = None
        model.train(was_training)
    return FourDVarOptimizationResult(analysis=analysis, control=final_control, costs=costs)


def real_fourdvar_optimize(
    model: RealAIFSModel,
    background_history: torch.Tensor,
    boundaries: torch.Tensor | None,
    observations: list[RealRadianceBatch],
    radiance_operator: PressureLevelRadianceOperator,
    background_std: torch.Tensor,
    outer_steps: int = 60,
    lr: float = 0.08,
    control_mask: torch.Tensor | None = None,
    tolerance: float = 1e-7,
    cost_reduction: Literal["mean", "sum"] = "mean",
    background_transform: BackgroundErrorTransform | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """Optimize 4D-Var while preserving the historical tuple return API."""
    result = real_fourdvar_optimize_result(
        model=model,
        background_history=background_history,
        boundaries=boundaries,
        observations=observations,
        radiance_operator=radiance_operator,
        background_std=background_std,
        outer_steps=outer_steps,
        lr=lr,
        control_mask=control_mask,
        tolerance=tolerance,
        cost_reduction=cost_reduction,
        background_transform=background_transform,
    )
    return result.analysis, result.costs
