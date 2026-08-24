#!/usr/bin/env python3
"""Run a forecast-background 4D-Var OSE with an explicit-graph checkpoint.

Dependencies:
  Runtime:
    - Python 3.9+
  Python packages:
    - torch
    - numpy
    - xarray
    - zarr (when the input is a Zarr store)
    - PyYAML
  External commands:
    - none
  Suggested environment modules:
    - module load python (site-dependent)
  Preflight checks:
    - PYTHONPATH=src python3 -c "import torch, numpy, xarray, zarr, yaml"
  Example:
    - PYTHONPATH=src python3 -m kim_da.experiments.assimilate_graph_ose --help

The experiment uses an earlier GNN forecast as the background, creates proxy
radiance observations from held-out analyses, and compares forecasts starting
from the background and analysis under the same non-oracle boundary sequence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch
import yaml

from kim_da.real_world import AnalysisDataset, NormalizationStats, PressureLevelRadianceOperator
from kim_da.real_world.assimilation import (
    RealRadianceBatch,
    real_fourdvar_cost,
    real_fourdvar_optimize_result,
)
from kim_da.real_world.background_error import ForecastErrorBackgroundTransform
from kim_da.real_world.config import RealAtmosphereSpec
from kim_da.real_world.factory import EXPLICIT_GRAPH_ARCHITECTURE, build_real_aifs
from kim_da.real_world.radiance import RealSatelliteChannelSet, default_real_channel_sets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test explicit-graph 4D-Var using a model forecast background."
    )
    parser.add_argument("--data", required=True, help="Held-out NetCDF or Zarr analysis dataset.")
    parser.add_argument("--checkpoint", required=True, help="Explicit-graph checkpoint.")
    parser.add_argument(
        "--namelist",
        type=Path,
        default=None,
        help="Optional YAML file containing assimilation.background_error settings.",
    )
    parser.add_argument(
        "--analysis-time",
        required=True,
        help="Exact analysis time, for example 2025-07-17T12:00:00.",
    )
    parser.add_argument("--stats", default=None, help="Optional normalization-stat NPZ override.")
    parser.add_argument("--background-lead", type=int, default=6)
    parser.add_argument("--window-steps", type=int, default=1)
    parser.add_argument("--forecast-steps", type=int, default=6)
    parser.add_argument("--outer-steps", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.25)
    parser.add_argument("--obs-points", type=int, default=100)
    parser.add_argument(
        "--validation-obs-points",
        type=int,
        default=0,
        help=(
            "Additional disjoint proxy-observation locations per time used only "
            "for independent O-B/O-A diagnostics."
        ),
    )
    parser.add_argument("--instrument", default="amsua")
    parser.add_argument("--case-id", default=None)
    parser.add_argument(
        "--evaluation-role",
        choices=("development", "independent_test", "legacy_mixed", "unspecified"),
        default="unspecified",
    )
    parser.add_argument(
        "--control-variables",
        nargs="+",
        default=["t"],
        help="State-variable groups allowed to receive an analysis increment.",
    )
    parser.add_argument(
        "--background-error",
        choices=("diagonal", "forecast_error"),
        default=None,
        help="Override the background-error type selected by the namelist.",
    )
    parser.add_argument(
        "--background-error-stats",
        type=Path,
        default=None,
        help="Forecast-error NPZ produced by estimate_background_error.",
    )
    parser.add_argument("--background-std", type=float, default=None)
    parser.add_argument("--background-std-scale", type=float, default=None)
    parser.add_argument(
        "--horizontal-sigma-grid",
        type=float,
        default=None,
        help="Optional scalar override for the estimated horizontal Gaussian sigma.",
    )
    parser.add_argument(
        "--observation-noise-scale",
        type=float,
        default=0.0,
        help="Multiplier on channel error std when perturbing synthetic observations.",
    )
    parser.add_argument("--interior-margin-degrees", type=float, default=2.0)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("forecasts/graph_4dvar_ose/result.json"),
    )
    parser.add_argument("--save-tensors", type=Path, default=None)
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available.")
    return torch.device(name)


def exact_time_index(times: np.ndarray, requested: str) -> int:
    target = np.datetime64(requested, "ns")
    matches = np.flatnonzero(times.astype("datetime64[ns]") == target)
    if len(matches) != 1:
        raise ValueError(f"analysis time {requested!r} was not found exactly once in the dataset.")
    return int(matches[0])


def variable_channel_indices(spec: RealAtmosphereSpec, variables: list[str]) -> list[int]:
    indices: list[int] = []
    nlev = len(spec.pressure_levels_hpa)
    for variable in variables:
        if variable in spec.upper_air_variables:
            start = spec.upper_air_variables.index(variable) * nlev
            indices.extend(range(start, start + nlev))
        elif variable in spec.surface_variables:
            indices.append(spec.upper_air_channels + spec.surface_variables.index(variable))
        else:
            raise ValueError(f"Unknown control variable {variable!r}.")
    return sorted(set(indices))


def load_background_error_settings(path: Path | None) -> dict[str, object]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream) or {}
    assimilation = document.get("assimilation", {})
    if not isinstance(assimilation, dict):
        raise ValueError("namelist assimilation section must be a mapping.")
    settings = assimilation.get("background_error", {})
    if not isinstance(settings, dict):
        raise ValueError("namelist assimilation.background_error must be a mapping.")
    result = dict(settings)
    if "diagonal_std" not in result and "background_error_std" in assimilation:
        result["diagonal_std"] = assimilation["background_error_std"]
    return result


def masked_rmse(error: torch.Tensor, mask: torch.Tensor) -> float:
    expanded_mask = mask.expand_as(error)
    denominator = expanded_mask.sum().clamp_min(1.0)
    return float(torch.sqrt(torch.sum(expanded_mask * error.square()) / denominator).cpu())


def masked_bias(error: torch.Tensor, mask: torch.Tensor) -> float:
    expanded_mask = mask.expand_as(error)
    denominator = expanded_mask.sum().clamp_min(1.0)
    return float((torch.sum(expanded_mask * error) / denominator).cpu())


def variable_channel_groups(spec: RealAtmosphereSpec) -> dict[str, list[int]]:
    """Return prognostic channel indices grouped by physical variable."""
    groups: dict[str, list[int]] = {}
    nlev = len(spec.pressure_levels_hpa)
    for variable_index, variable in enumerate(spec.upper_air_variables):
        start = variable_index * nlev
        groups[variable] = list(range(start, start + nlev))
    for variable_index, variable in enumerate(spec.surface_variables):
        groups[variable] = [spec.upper_air_channels + variable_index]
    return groups


def make_proxy_observations(
    truth_states: torch.Tensor,
    *,
    window_steps: int,
    channel_set: RealSatelliteChannelSet,
    latlon: torch.Tensor,
    error_std: torch.Tensor,
    operator: PressureLevelRadianceOperator,
    noise_scale: float,
) -> list[RealRadianceBatch]:
    """Generate a fixed-location proxy-observation sequence from truth states."""
    observations: list[RealRadianceBatch] = []
    for time_index in range(window_steps + 1):
        with torch.no_grad():
            values = operator.observe_points(truth_states[:, time_index], channel_set, latlon)
            if noise_scale:
                noise = error_std.view(1, -1, 1) * torch.randn_like(values)
                values = values + noise_scale * noise
        observations.append(
            RealRadianceBatch(
                time_index=time_index,
                channel_set=channel_set,
                latlon=latlon,
                values=values.detach(),
                error_std=error_std,
            )
        )
    return observations


def _departure_summary(
    o_minus_b: torch.Tensor,
    o_minus_a: torch.Tensor,
    error_std: torch.Tensor,
) -> dict[str, float]:
    normalized_b = o_minus_b / error_std
    normalized_a = o_minus_a / error_std
    background_rms = torch.sqrt(torch.mean(normalized_b.square()))
    analysis_rms = torch.sqrt(torch.mean(normalized_a.square()))
    return {
        "o_minus_b_bias": float(o_minus_b.mean().cpu()),
        "o_minus_a_bias": float(o_minus_a.mean().cpu()),
        "o_minus_b_rmse": float(torch.sqrt(torch.mean(o_minus_b.square())).cpu()),
        "o_minus_a_rmse": float(torch.sqrt(torch.mean(o_minus_a.square())).cpu()),
        "o_minus_b_normalized_rms": float(background_rms.cpu()),
        "o_minus_a_normalized_rms": float(analysis_rms.cpu()),
        "normalized_rms_improvement_percent": float(
            (100.0 * (background_rms - analysis_rms) / background_rms.clamp_min(1e-12)).cpu()
        ),
    }


def observation_departure_diagnostics(
    background_states: torch.Tensor,
    analysis_states: torch.Tensor,
    observations: list[RealRadianceBatch],
    operator: PressureLevelRadianceOperator,
) -> dict[str, object] | None:
    """Return paired O-B/O-A diagnostics without adding observations to the cost."""
    if not observations:
        return None
    background_departures: list[torch.Tensor] = []
    analysis_departures: list[torch.Tensor] = []
    errors: list[torch.Tensor] = []
    by_time: list[dict[str, object]] = []
    for observation in observations:
        with torch.no_grad():
            background_hx = operator.observe_points(
                background_states[:, observation.time_index],
                observation.channel_set,
                observation.latlon,
            )
            analysis_hx = operator.observe_points(
                analysis_states[:, observation.time_index],
                observation.channel_set,
                observation.latlon,
            )
            values = observation.values.to(background_hx)
            error = observation.error_std.to(background_hx).view(1, -1, 1).expand_as(values)
            o_minus_b = values - background_hx
            o_minus_a = values - analysis_hx
        background_departures.append(o_minus_b)
        analysis_departures.append(o_minus_a)
        errors.append(error)
        by_time.append(
            {
                "time_index": observation.time_index,
                "scalar_observations": int(values.numel()),
                **_departure_summary(o_minus_b, o_minus_a, error),
            }
        )

    all_background = torch.cat(background_departures, dim=2)
    all_analysis = torch.cat(analysis_departures, dim=2)
    all_errors = torch.cat(errors, dim=2)
    channel_names = observations[0].channel_set.channels
    by_channel = {
        str(channel): {
            "scalar_observations": int(all_background[:, index].numel()),
            **_departure_summary(
                all_background[:, index],
                all_analysis[:, index],
                all_errors[:, index],
            ),
        }
        for index, channel in enumerate(channel_names)
    }
    return {
        "scalar_observations": int(all_background.numel()),
        "aggregate": _departure_summary(all_background, all_analysis, all_errors),
        "by_time": by_time,
        "by_channel": by_channel,
    }


def trajectory_metrics(
    background_states: torch.Tensor,
    analysis_states: torch.Tensor,
    truth_states: torch.Tensor,
    loss_mask: torch.Tensor,
    variable_indices: list[int],
    variable_groups: dict[str, list[int]],
    channel_scale: torch.Tensor,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    variable_mask = loss_mask[:, variable_indices]
    physical_scale = channel_scale.to(
        device=truth_states.device, dtype=truth_states.dtype
    ).reshape(1, 1, -1, 1, 1)
    for lead in range(truth_states.shape[1]):
        background_error = background_states[:, lead] - truth_states[:, lead]
        analysis_error = analysis_states[:, lead] - truth_states[:, lead]
        background_rmse = masked_rmse(background_error, loss_mask)
        analysis_rmse = masked_rmse(analysis_error, loss_mask)
        background_variable_rmse = masked_rmse(
            background_error[:, variable_indices], variable_mask
        )
        analysis_variable_rmse = masked_rmse(analysis_error[:, variable_indices], variable_mask)
        per_variable: dict[str, dict[str, float]] = {}
        for variable, indices in variable_groups.items():
            mask = loss_mask[:, indices]
            background_normalized = background_error[:, indices]
            analysis_normalized = analysis_error[:, indices]
            scale = physical_scale[:, :, indices, :, :][:, 0]
            background_physical = background_normalized * scale
            analysis_physical = analysis_normalized * scale
            background_variable = masked_rmse(background_normalized, mask)
            analysis_variable = masked_rmse(analysis_normalized, mask)
            per_variable[variable] = {
                "background_rmse_normalized": background_variable,
                "analysis_rmse_normalized": analysis_variable,
                "impact_percent": 100.0
                * (background_variable - analysis_variable)
                / max(background_variable, 1e-12),
                "background_bias_normalized": masked_bias(background_normalized, mask),
                "analysis_bias_normalized": masked_bias(analysis_normalized, mask),
                "background_rmse_physical": masked_rmse(background_physical, mask),
                "analysis_rmse_physical": masked_rmse(analysis_physical, mask),
                "background_bias_physical": masked_bias(background_physical, mask),
                "analysis_bias_physical": masked_bias(analysis_physical, mask),
            }
        rows.append(
            {
                "lead_hours": lead,
                "background_rmse_normalized": background_rmse,
                "analysis_rmse_normalized": analysis_rmse,
                "impact_percent": 100.0
                * (background_rmse - analysis_rmse)
                / max(background_rmse, 1e-12),
                "background_control_variable_rmse_normalized": background_variable_rmse,
                "analysis_control_variable_rmse_normalized": analysis_variable_rmse,
                "control_variable_impact_percent": 100.0
                * (background_variable_rmse - analysis_variable_rmse)
                / max(background_variable_rmse, 1e-12),
                "variables": per_variable,
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    if args.background_lead < 1:
        raise ValueError("--background-lead must be at least 1.")
    if args.window_steps < 1:
        raise ValueError("--window-steps must be at least 1 for a genuine 4D-Var test.")
    if args.forecast_steps < args.window_steps:
        raise ValueError("--forecast-steps must be at least --window-steps.")
    if args.obs_points < 1:
        raise ValueError("--obs-points must be positive.")
    if args.validation_obs_points < 0:
        raise ValueError("--validation-obs-points cannot be negative.")

    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    background_settings = load_background_error_settings(args.namelist)
    background_error_type = args.background_error or str(
        background_settings.get("type", "diagonal")
    )
    if background_error_type not in {"diagonal", "forecast_error"}:
        raise ValueError(
            "background-error type must be 'diagonal' or 'forecast_error', got "
            f"{background_error_type!r}."
        )
    diagonal_std = (
        args.background_std
        if args.background_std is not None
        else float(background_settings.get("diagonal_std", 0.35))
    )
    if diagonal_std <= 0:
        raise ValueError("background-error diagonal_std must be positive.")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_config = checkpoint.get("model_config", {})
    if model_config.get("architecture") != EXPLICIT_GRAPH_ARCHITECTURE:
        raise ValueError(
            "This experiment requires an explicit_graph_gnn checkpoint; got "
            f"{model_config.get('architecture')!r}."
        )
    domain = checkpoint["domain"]
    spec = checkpoint["spec"]
    if args.stats:
        stats = NormalizationStats.from_npz(args.stats)
    else:
        stats = NormalizationStats(checkpoint["stats_mean"], checkpoint["stats_std"])

    dataset = AnalysisDataset(args.data, domain, spec, stats=stats)
    analysis_index = exact_time_index(dataset.times, args.analysis_time)
    initial_end = analysis_index - args.background_lead
    initial_start = initial_end - spec.history + 1
    final_index = analysis_index + args.forecast_steps
    if initial_start < 0 or final_index >= len(dataset.times):
        raise ValueError("The requested experiment extends beyond the available data times.")

    model = build_real_aifs(domain, spec, model_config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.set_static_fields(dataset.static_fields)
    model.eval().requires_grad_(False)

    initial_history = torch.stack(
        [dataset._read_state(index) for index in range(initial_start, initial_end + 1)], dim=0
    ).unsqueeze(0).to(device)
    truth_states = torch.stack(
        [dataset._read_state(index) for index in range(analysis_index, final_index + 1)], dim=0
    ).unsqueeze(0).to(device)
    loss_mask = dataset.loss_mask.to(device=device, dtype=truth_states.dtype).unsqueeze(0)

    with torch.no_grad():
        spinup = model.differentiable_rollout(initial_history, args.background_lead)
        background_history = torch.cat([initial_history, spinup], dim=1)[:, -spec.history :]
        free_background_forecast = model.differentiable_rollout(
            background_history, args.forecast_steps
        )
        fixed_boundaries = free_background_forecast.detach()
        background_forecast = model.differentiable_rollout(
            background_history,
            args.forecast_steps,
            boundaries=fixed_boundaries,
        )

    channel_sets = default_real_channel_sets()
    if args.instrument not in channel_sets:
        raise ValueError(
            f"Unknown instrument {args.instrument!r}; choose from {sorted(channel_sets)}."
        )
    channel_set = channel_sets[args.instrument]
    operator = PressureLevelRadianceOperator(domain, spec, stats.mean, stats.std)
    margin = args.interior_margin_degrees
    if 2 * margin >= min(domain.lat_max - domain.lat_min, domain.lon_max - domain.lon_min):
        raise ValueError("--interior-margin-degrees is too large for the domain.")
    total_points = args.obs_points + args.validation_obs_points
    latitudes = torch.empty(total_points, device=device).uniform_(
        domain.lat_min + margin, domain.lat_max - margin
    )
    longitudes = torch.empty(total_points, device=device).uniform_(
        domain.lon_min + margin, domain.lon_max - margin
    )
    all_latlon = torch.stack([latitudes, longitudes], dim=1)
    latlon = all_latlon[: args.obs_points]
    validation_latlon = all_latlon[args.obs_points :]
    error_std = torch.tensor(channel_set.error_std, device=device, dtype=truth_states.dtype)
    observations = make_proxy_observations(
        truth_states,
        window_steps=args.window_steps,
        channel_set=channel_set,
        latlon=latlon,
        error_std=error_std,
        operator=operator,
        noise_scale=args.observation_noise_scale,
    )
    validation_observations = make_proxy_observations(
        truth_states,
        window_steps=args.window_steps,
        channel_set=channel_set,
        latlon=validation_latlon,
        error_std=error_std,
        operator=operator,
        noise_scale=args.observation_noise_scale,
    ) if args.validation_obs_points else []

    control_indices = variable_channel_indices(spec, args.control_variables)
    control_mask = torch.zeros_like(background_history[:, -1])
    control_mask[:, control_indices] = loss_mask[:, control_indices]
    background_std = torch.full(
        (spec.prognostic_channels, 1, 1),
        diagonal_std,
        device=device,
        dtype=truth_states.dtype,
    )
    background_transform = None
    background_error_metadata: dict[str, object] = {
        "type": "diagonal",
        "diagonal_std": diagonal_std,
        "source": "legacy_direct_increment",
    }
    if background_error_type == "forecast_error":
        configured_path = background_settings.get("forecast_error_stats")
        statistics_path = args.background_error_stats or (
            Path(str(configured_path)) if configured_path else None
        )
        if statistics_path is None:
            raise ValueError(
                "forecast_error requires --background-error-stats or "
                "assimilation.background_error.forecast_error_stats."
            )
        standard_deviation_scale = (
            args.background_std_scale
            if args.background_std_scale is not None
            else float(background_settings.get("standard_deviation_scale", 1.0))
        )
        configured_sigma = background_settings.get("horizontal_sigma_grid")
        sigma_override = args.horizontal_sigma_grid
        if sigma_override is None and configured_sigma is not None:
            sigma_override = float(configured_sigma)
        background_transform = ForecastErrorBackgroundTransform.from_npz(
            statistics_path,
            standard_deviation_scale=standard_deviation_scale,
            horizontal_sigma_grid=sigma_override,
            active_channels=control_indices,
        ).to(device)
        background_error_metadata = background_transform.metadata()
        background_error_metadata.update(
            {
                "statistics_path": str(statistics_path),
                "standard_deviation_scale": standard_deviation_scale,
                "source": "gnn_forecast_minus_analysis",
            }
        )

    optimization = real_fourdvar_optimize_result(
        model=model,
        background_history=background_history,
        boundaries=fixed_boundaries[:, : args.window_steps],
        observations=observations,
        radiance_operator=operator,
        background_std=background_std,
        outer_steps=args.outer_steps,
        lr=args.lr,
        control_mask=control_mask,
        cost_reduction="sum",
        background_transform=background_transform,
    )
    analysis = optimization.analysis
    costs = optimization.costs

    analysis_history = torch.cat([background_history[:, :-1], analysis[:, None]], dim=1)
    with torch.no_grad():
        analysis_forecast = model.differentiable_rollout(
            analysis_history,
            args.forecast_steps,
            boundaries=fixed_boundaries,
        )
        background_states = torch.cat([background_history[:, -1:], background_forecast], dim=1)
        analysis_states = torch.cat([analysis[:, None], analysis_forecast], dim=1)
        _, initial_components = real_fourdvar_cost(
            model,
            torch.zeros_like(background_history[:, -1]),
            background_history[:, -1],
            background_history[:, :-1],
            fixed_boundaries[:, : args.window_steps],
            observations,
            operator,
            background_std,
            control_mask,
            cost_reduction="sum",
            background_transform=background_transform,
        )
        _, final_components = real_fourdvar_cost(
            model,
            optimization.control,
            background_history[:, -1],
            background_history[:, :-1],
            fixed_boundaries[:, : args.window_steps],
            observations,
            operator,
            background_std,
            control_mask,
            cost_reduction="sum",
            background_transform=background_transform,
        )

    metrics = trajectory_metrics(
        background_states,
        analysis_states,
        truth_states,
        loss_mask,
        control_indices,
        variable_channel_groups(spec),
        stats.std,
    )
    scalar_observations = sum(obs.values.numel() for obs in observations)
    initial_innovation_rms = float(
        torch.sqrt(2.0 * initial_components.observation / max(scalar_observations, 1)).cpu()
    )
    final_innovation_rms = float(
        torch.sqrt(2.0 * final_components.observation / max(scalar_observations, 1)).cpu()
    )
    observation_departures = {
        "assimilated": observation_departure_diagnostics(
            background_states,
            analysis_states,
            observations,
            operator,
        ),
        "withheld": observation_departure_diagnostics(
            background_states,
            analysis_states,
            validation_observations,
            operator,
        ),
    }
    minimum_partition_separation = None
    if args.validation_obs_points:
        minimum_partition_separation = float(
            torch.cdist(latlon.detach().cpu(), validation_latlon.detach().cpu()).min()
        )
    increment = analysis - background_history[:, -1]
    controlled_increment = increment[:, control_indices]
    increment_by_variable: dict[str, dict[str, float]] = {}
    for variable, indices in variable_channel_groups(spec).items():
        variable_increment = increment[:, indices]
        physical_scale = stats.std.to(
            device=device, dtype=variable_increment.dtype
        )[indices]
        physical_increment = variable_increment * physical_scale
        increment_by_variable[variable] = {
            "rms_normalized": float(torch.sqrt(torch.mean(variable_increment.square())).cpu()),
            "max_abs_normalized": float(variable_increment.abs().max().cpu()),
            "rms_physical": float(torch.sqrt(torch.mean(physical_increment.square())).cpu()),
            "max_abs_physical": float(physical_increment.abs().max().cpu()),
        }
    result = {
        "checkpoint": str(args.checkpoint),
        "case_id": args.case_id,
        "evaluation_role": args.evaluation_role,
        "architecture": model_config["architecture"],
        "data": str(args.data),
        "analysis_time": str(dataset.times[analysis_index]),
        "device": str(device),
        "background_lead_hours": args.background_lead,
        "window_steps": args.window_steps,
        "forecast_steps": args.forecast_steps,
        "instrument": args.instrument,
        "obs_points_per_time": args.obs_points,
        "validation_obs_points_per_time": args.validation_obs_points,
        "scalar_observations": scalar_observations,
        "validation_scalar_observations": sum(
            obs.values.numel() for obs in validation_observations
        ),
        "observation_noise_scale": args.observation_noise_scale,
        "observation_partition": {
            "method": "disjoint_random_spatial_locations",
            "seed": args.seed,
            "same_locations_reused_across_window": True,
            "minimum_cross_partition_distance_degrees": minimum_partition_separation,
            "withheld_used_in_cost_function": False,
        },
        "observation_departures": observation_departures,
        "control_variables": args.control_variables,
        "background_error": background_error_metadata,
        "controlled_state_elements": int(control_mask.sum().item()),
        "boundary_source": "detached_free_background_forecast",
        "cost_reduction": "sum",
        "optimizer_iterations": len(costs) - 1,
        "cost_history": costs,
        "initial_cost_components": {
            "background": float(initial_components.background.cpu()),
            "observation": float(initial_components.observation.cpu()),
        },
        "final_cost_components": {
            "background": float(final_components.background.cpu()),
            "observation": float(final_components.observation.cpu()),
        },
        "normalized_innovation_rms": {
            "background": initial_innovation_rms,
            "analysis": final_innovation_rms,
        },
        "analysis_increment_normalized": {
            "controlled_rms": float(torch.sqrt(torch.mean(controlled_increment.square())).cpu()),
            "controlled_max_abs": float(controlled_increment.abs().max().cpu()),
        },
        "analysis_increment_by_variable": increment_by_variable,
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.save_tensors:
        args.save_tensors.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "background_states": background_states.cpu(),
                "analysis_states": analysis_states.cpu(),
                "truth_states": truth_states.cpu(),
                "control_mask": control_mask.cpu(),
                "latlon": latlon.cpu(),
                "validation_latlon": validation_latlon.cpu(),
                "result": result,
            },
            args.save_tensors,
        )

    print(f"architecture={result['architecture']} device={device}")
    print(
        f"cost={costs[0]:.6g}->{costs[-1]:.6g} "
        f"iterations={len(costs) - 1} observations={result['scalar_observations']}"
    )
    print(
        f"normalized_innovation_rms={initial_innovation_rms:.6f}->{final_innovation_rms:.6f} "
        f"increment_rms={result['analysis_increment_normalized']['controlled_rms']:.6g}"
    )
    for row in metrics:
        print(
            f"T+{row['lead_hours']:02d}h all={row['background_rmse_normalized']:.6f}"
            f"->{row['analysis_rmse_normalized']:.6f} ({row['impact_percent']:+.2f}%) "
            f"control={row['background_control_variable_rmse_normalized']:.6f}"
            f"->{row['analysis_control_variable_rmse_normalized']:.6f} "
            f"({row['control_variable_impact_percent']:+.2f}%)"
        )
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
