from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SatelliteInstrument:
    name: str
    channels: int
    variable_index: int
    peak_level: torch.Tensor
    width: float
    error_std: float

    def weights(self, levels: torch.Tensor, device: torch.device | None = None) -> torch.Tensor:
        peaks = self.peak_level.to(device=device, dtype=levels.dtype)
        lev = levels.to(device=device, dtype=levels.dtype)
        w = torch.exp(-0.5 * ((lev[None, :] - peaks[:, None]) / self.width) ** 2)
        return w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)


def default_instruments(device: torch.device | None = None) -> dict[str, SatelliteInstrument]:
    return {
        "amsua": SatelliteInstrument(
            name="amsua",
            channels=6,
            variable_index=1,
            peak_level=torch.tensor([1000, 850, 700, 500, 300, 150], device=device, dtype=torch.float32),
            width=140.0,
            error_std=0.7,
        ),
        "mhs": SatelliteInstrument(
            name="mhs",
            channels=5,
            variable_index=2,
            peak_level=torch.tensor([900, 700, 500, 350, 250], device=device, dtype=torch.float32),
            width=120.0,
            error_std=1.0,
        ),
        "iasi": SatelliteInstrument(
            name="iasi",
            channels=12,
            variable_index=1,
            peak_level=torch.linspace(1000, 100, 12, device=device),
            width=90.0,
            error_std=0.5,
        ),
    }


class DifferentiableRadianceOperator:
    """Toy differentiable radiance operator for AMSU-A, MHS, and IASI-like data."""

    def __init__(self, levels_hpa: torch.Tensor | None = None) -> None:
        if levels_hpa is None:
            levels_hpa = torch.tensor([1000, 925, 850, 700, 500, 300, 200, 100], dtype=torch.float32)
        self.levels_hpa = levels_hpa

    def pseudo_profile(self, state: torch.Tensor, variable_index: int) -> torch.Tensor:
        base = state[:, variable_index]
        lapse = torch.linspace(1.1, -0.8, self.levels_hpa.numel(), device=state.device, dtype=state.dtype)
        profile = base[:, None] + lapse[None, :, None, None]
        return profile

    def observe(
        self,
        state: torch.Tensor,
        instrument: SatelliteInstrument,
        points_yx: torch.Tensor,
    ) -> torch.Tensor:
        if state.ndim != 4:
            raise ValueError("Expected state shape [batch, variables, ny, nx].")
        profile = self.pseudo_profile(state, instrument.variable_index)
        weights = instrument.weights(self.levels_hpa, device=state.device).to(dtype=state.dtype)
        brightness = torch.einsum("cl, blyx -> bcyx", weights, profile)
        surface_term = 0.03 * state[:, -2:-1]
        brightness = brightness + surface_term
        y = points_yx[:, 0].long().clamp(0, state.shape[-2] - 1)
        x = points_yx[:, 1].long().clamp(0, state.shape[-1] - 1)
        return brightness[:, :, y, x]
