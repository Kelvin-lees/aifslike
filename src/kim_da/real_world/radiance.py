from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .config import EastAsiaDomain, RealAtmosphereSpec


@dataclass(frozen=True)
class RealSatelliteChannelSet:
    name: str
    channels: tuple[str, ...]
    variable: str
    peak_levels_hpa: tuple[float, ...]
    widths_hpa: tuple[float, ...]
    error_std: tuple[float, ...]


def default_real_channel_sets() -> dict[str, RealSatelliteChannelSet]:
    return {
        "amsua": RealSatelliteChannelSet(
            name="amsua",
            channels=("5", "6", "7", "8", "9", "10", "11", "12", "13", "14"),
            variable="t",
            peak_levels_hpa=(850, 700, 600, 500, 400, 300, 250, 200, 150, 100),
            widths_hpa=(150, 140, 130, 120, 110, 100, 90, 80, 70, 60),
            error_std=(0.35, 0.35, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.75, 0.9),
        ),
        "mhs": RealSatelliteChannelSet(
            name="mhs",
            channels=("3", "4", "5"),
            variable="q",
            peak_levels_hpa=(700, 500, 300),
            widths_hpa=(180, 140, 100),
            error_std=(1.2, 1.4, 1.6),
        ),
        "iasi_temperature": RealSatelliteChannelSet(
            name="iasi_temperature",
            channels=tuple(str(i) for i in range(1, 17)),
            variable="t",
            peak_levels_hpa=(1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 80, 60, 50, 40),
            widths_hpa=(80,) * 16,
            error_std=(0.45,) * 16,
        ),
        # GK2A AMI / Himawari water-vapor proxy (3 WV channels at 6.3/6.9/7.3 um).
        # Real IR window channels would need surface emissivity treatment — left
        # to RTTOV integration (Scope B / real-data path).
        "gk2a_wv": RealSatelliteChannelSet(
            name="gk2a_wv",
            channels=("6.3um", "6.9um", "7.3um"),
            variable="q",
            peak_levels_hpa=(300, 500, 700),
            widths_hpa=(80, 100, 120),
            error_std=(1.0, 1.2, 1.5),
        ),
    }


class PressureLevelRadianceOperator:
    """Differentiable pressure-level radiance approximation.

    This is the research bridge before RTTOV/CRTM. It maps model pressure-level
    temperature or humidity channels to brightness-temperature-like observations
    with Gaussian vertical weighting functions and bilinear horizontal sampling.
    """

    def __init__(
        self,
        domain: EastAsiaDomain,
        spec: RealAtmosphereSpec,
        normalization_mean: torch.Tensor | None = None,
        normalization_std: torch.Tensor | None = None,
    ) -> None:
        self.domain = domain
        self.spec = spec
        self.levels = torch.tensor(spec.pressure_levels_hpa, dtype=torch.float32)
        if (normalization_mean is None) != (normalization_std is None):
            raise ValueError("normalization_mean and normalization_std must be provided together.")
        self.normalization_mean = normalization_mean
        self.normalization_std = normalization_std

    def physical_state(self, state: torch.Tensor) -> torch.Tensor:
        if self.normalization_mean is None or self.normalization_std is None:
            return state
        mean = self.normalization_mean.to(device=state.device, dtype=state.dtype)
        std = self.normalization_std.to(device=state.device, dtype=state.dtype).clamp_min(1e-6)
        return state * std + mean

    def _profile(self, state: torch.Tensor, variable: str) -> torch.Tensor:
        nlev = len(self.spec.pressure_levels_hpa)
        start = self.spec.upper_air_variables.index(variable) * nlev
        return state[:, start : start + nlev]

    def _weights(self, channel_set: RealSatelliteChannelSet, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        levels = self.levels.to(device=device, dtype=dtype)
        peaks = torch.tensor(channel_set.peak_levels_hpa, device=device, dtype=dtype)
        widths = torch.tensor(channel_set.widths_hpa, device=device, dtype=dtype).clamp_min(1.0)
        w = torch.exp(-0.5 * ((levels[None, :] - peaks[:, None]) / widths[:, None]) ** 2)
        return w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)

    def observe_grid(self, state: torch.Tensor, channel_set: RealSatelliteChannelSet) -> torch.Tensor:
        state = self.physical_state(state)
        profile = self._profile(state, channel_set.variable)
        weights = self._weights(channel_set, state.device, state.dtype)
        radiance = torch.einsum("cl,blyx->bcyx", weights, profile)
        if "sst" in self.spec.surface_variables:
            sst_idx = self.spec.upper_air_channels + self.spec.surface_variables.index("sst")
            radiance = radiance + 0.01 * state[:, sst_idx : sst_idx + 1]
        return radiance

    def observe_points(
        self,
        state: torch.Tensor,
        channel_set: RealSatelliteChannelSet,
        latlon: torch.Tensor,
    ) -> torch.Tensor:
        grid_values = self.observe_grid(state, channel_set)
        lat = latlon[:, 0]
        lon = latlon[:, 1]
        y = 2.0 * (lat - self.domain.lat_min) / (self.domain.lat_max - self.domain.lat_min) - 1.0
        x = 2.0 * (lon - self.domain.lon_min) / (self.domain.lon_max - self.domain.lon_min) - 1.0
        sample_grid = torch.stack([x, y], dim=-1).view(1, -1, 1, 2).to(grid_values.device, grid_values.dtype)
        sample_grid = sample_grid.expand(grid_values.shape[0], -1, -1, -1)
        sampled = F.grid_sample(grid_values, sample_grid, mode="bilinear", align_corners=True)
        return sampled[..., 0]
