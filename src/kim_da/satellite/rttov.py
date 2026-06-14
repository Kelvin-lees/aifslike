from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from kim_da.real_world.config import EastAsiaDomain, RealAtmosphereSpec


@dataclass(frozen=True)
class RTTOVProfileBatch:
    """RTTOV-ready profile tensors in physical units."""

    pressure_hpa: torch.Tensor
    temperature_k: torch.Tensor
    specific_humidity_kgkg: torch.Tensor
    surface: torch.Tensor
    angles_deg: torch.Tensor
    surface_names: tuple[str, ...]
    batch_size: int
    points_per_batch: int


class RTTOVBackend(Protocol):
    """Backend boundary required for differentiable RTTOV integration."""

    def simulate(
        self,
        pressure_hpa: np.ndarray,
        temperature_k: np.ndarray,
        specific_humidity_kgkg: np.ndarray,
        surface: np.ndarray,
        angles_deg: np.ndarray,
        channels: np.ndarray,
    ) -> np.ndarray:
        """Return brightness temperatures/radiances with shape [profiles, channels]."""

    def k_matrix(
        self,
        pressure_hpa: np.ndarray,
        temperature_k: np.ndarray,
        specific_humidity_kgkg: np.ndarray,
        surface: np.ndarray,
        angles_deg: np.ndarray,
        channels: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return Jacobians for temperature, humidity, and surface inputs."""


class RTTOV14Backend:
    """Connection point for a local RTTOV 14 Python/Fortran wrapper.

    Supply callables that invoke the site's RTTOV installation. `forward_runner`
    must return `[profile, channel]`. `k_runner` must return Jacobians shaped
    `[profile, channel, level]`, `[profile, channel, level]`, and
    `[profile, channel, surface_variable]`.
    """

    def __init__(
        self,
        forward_runner: Callable[..., np.ndarray] | None = None,
        k_runner: Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
        coefficient_file: str | None = None,
    ) -> None:
        self.forward_runner = forward_runner
        self.k_runner = k_runner
        self.coefficient_file = coefficient_file

    def _require_runner(self) -> None:
        if self.forward_runner is None or self.k_runner is None:
            raise RuntimeError(
                "RTTOV14 backend is not configured. Install RTTOV 14, load the "
                "instrument coefficient file, and provide forward_runner and k_runner "
                "callables. See docs/satellite_l1b_rttov_strategy.md."
            )

    def simulate(self, *args: np.ndarray) -> np.ndarray:
        self._require_runner()
        assert self.forward_runner is not None
        return np.asarray(self.forward_runner(*args, coefficient_file=self.coefficient_file), dtype=np.float32)

    def k_matrix(self, *args: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._require_runner()
        assert self.k_runner is not None
        result = self.k_runner(*args, coefficient_file=self.coefficient_file)
        return tuple(np.asarray(value, dtype=np.float32) for value in result)  # type: ignore[return-value]


class MockRTTOVBackend:
    """Deterministic linear backend for integration tests without RTTOV."""

    def simulate(
        self,
        pressure_hpa: np.ndarray,
        temperature_k: np.ndarray,
        specific_humidity_kgkg: np.ndarray,
        surface: np.ndarray,
        angles_deg: np.ndarray,
        channels: np.ndarray,
    ) -> np.ndarray:
        del pressure_hpa, angles_deg
        nchan = len(channels)
        t_weight = np.linspace(1.0, 2.0, temperature_k.shape[1], dtype=np.float32)
        t_weight /= t_weight.sum()
        q_weight = np.linspace(2.0, 1.0, specific_humidity_kgkg.shape[1], dtype=np.float32)
        q_weight /= q_weight.sum()
        base = temperature_k @ t_weight + 100.0 * (specific_humidity_kgkg @ q_weight)
        if surface.shape[1]:
            base = base + 0.01 * surface[:, 0]
        return np.repeat(base[:, None], nchan, axis=1)

    def k_matrix(
        self,
        pressure_hpa: np.ndarray,
        temperature_k: np.ndarray,
        specific_humidity_kgkg: np.ndarray,
        surface: np.ndarray,
        angles_deg: np.ndarray,
        channels: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        del pressure_hpa, angles_deg
        nprofile, nlevel = temperature_k.shape
        nchan = len(channels)
        t_weight = np.linspace(1.0, 2.0, nlevel, dtype=np.float32)
        t_weight /= t_weight.sum()
        q_weight = np.linspace(2.0, 1.0, specific_humidity_kgkg.shape[1], dtype=np.float32)
        q_weight = 100.0 * q_weight / q_weight.sum()
        kt = np.broadcast_to(t_weight, (nprofile, nchan, nlevel)).copy()
        kq = np.broadcast_to(q_weight, (nprofile, nchan, nlevel)).copy()
        ks = np.zeros((nprofile, nchan, surface.shape[1]), dtype=np.float32)
        if surface.shape[1]:
            ks[:, :, 0] = 0.01
        return kt, kq, ks


class _RTTOVAutogradFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        temperature: torch.Tensor,
        humidity: torch.Tensor,
        surface: torch.Tensor,
        pressure: torch.Tensor,
        angles: torch.Tensor,
        channels: torch.Tensor,
        backend: RTTOVBackend,
    ) -> torch.Tensor:
        arrays = [
            value.detach().to(device="cpu", dtype=torch.float32).numpy()
            for value in (pressure, temperature, humidity, surface, angles, channels)
        ]
        pressure_np, temperature_np, humidity_np, surface_np, angles_np, channels_np = arrays
        output = backend.simulate(
            pressure_np, temperature_np, humidity_np, surface_np, angles_np, channels_np
        )
        kt, kq, ks = backend.k_matrix(
            pressure_np, temperature_np, humidity_np, surface_np, angles_np, channels_np
        )
        device, dtype = temperature.device, temperature.dtype
        ctx.save_for_backward(
            torch.as_tensor(kt, device=device, dtype=dtype),
            torch.as_tensor(kq, device=device, dtype=dtype),
            torch.as_tensor(ks, device=device, dtype=dtype),
        )
        return torch.as_tensor(output, device=device, dtype=dtype)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        kt, kq, ks = ctx.saved_tensors
        grad_t = torch.einsum("pc,pcl->pl", grad_output, kt)
        grad_q = torch.einsum("pc,pcl->pl", grad_output, kq)
        grad_s = torch.einsum("pc,pcs->ps", grad_output, ks)
        return grad_t, grad_q, grad_s, None, None, None, None


class DifferentiableRTTOV(nn.Module):
    """PyTorch RTTOV operator whose backward pass uses RTTOV K Jacobians."""

    def __init__(self, backend: RTTOVBackend, channels: list[int]) -> None:
        super().__init__()
        self.backend = backend
        self.register_buffer("channels", torch.tensor(channels, dtype=torch.int32))

    def forward(self, profiles: RTTOVProfileBatch) -> torch.Tensor:
        output = _RTTOVAutogradFunction.apply(
            profiles.temperature_k,
            profiles.specific_humidity_kgkg,
            profiles.surface,
            profiles.pressure_hpa,
            profiles.angles_deg,
            self.channels,
            self.backend,
        )
        return output.reshape(profiles.batch_size, profiles.points_per_batch, -1).transpose(1, 2)


def _sample_grid(state: torch.Tensor, latlon: torch.Tensor, domain: EastAsiaDomain) -> torch.Tensor:
    lat = latlon[:, 0].to(state)
    lon = latlon[:, 1].to(state)
    y = 2.0 * (lat - domain.lat_min) / (domain.lat_max - domain.lat_min) - 1.0
    x = 2.0 * (lon - domain.lon_min) / (domain.lon_max - domain.lon_min) - 1.0
    grid = torch.stack([x, y], dim=-1).view(1, -1, 1, 2).expand(state.shape[0], -1, -1, -1)
    return F.grid_sample(state, grid, mode="bilinear", align_corners=True)[..., 0]


def state_to_rttov_profiles(
    physical_state: torch.Tensor,
    latlon: torch.Tensor,
    sensor_zenith_deg: torch.Tensor,
    sensor_azimuth_deg: torch.Tensor,
    domain: EastAsiaDomain,
    spec: RealAtmosphereSpec,
    surface_names: tuple[str, ...] = ("sp", "t2m", "sst"),
) -> RTTOVProfileBatch:
    """Sample model fields and assemble a minimal RTTOV profile batch."""
    if physical_state.ndim != 4:
        raise ValueError("physical_state must have shape [batch, channels, ny, nx].")
    nlev = len(spec.pressure_levels_hpa)
    t_start = spec.upper_air_variables.index("t") * nlev
    q_start = spec.upper_air_variables.index("q") * nlev
    temperature = _sample_grid(physical_state[:, t_start : t_start + nlev], latlon, domain)
    humidity = _sample_grid(physical_state[:, q_start : q_start + nlev], latlon, domain)
    surface_fields = []
    for name in surface_names:
        if name not in spec.surface_variables:
            raise ValueError(f"Required RTTOV surface variable {name!r} is not in the model state.")
        index = spec.upper_air_channels + spec.surface_variables.index(name)
        surface_fields.append(_sample_grid(physical_state[:, index : index + 1], latlon, domain))
    surface = torch.cat(surface_fields, dim=1)
    batch, _, points = temperature.shape
    angles = torch.stack([sensor_zenith_deg, sensor_azimuth_deg], dim=1).to(physical_state)
    angles = angles.unsqueeze(0).expand(batch, -1, -1).reshape(batch * points, 2)
    pressure = torch.tensor(spec.pressure_levels_hpa, device=physical_state.device, dtype=physical_state.dtype)
    pressure = pressure.unsqueeze(0).expand(batch * points, -1)
    return RTTOVProfileBatch(
        pressure_hpa=pressure,
        temperature_k=temperature.transpose(1, 2).reshape(batch * points, nlev),
        specific_humidity_kgkg=humidity.transpose(1, 2).reshape(batch * points, nlev),
        surface=surface.transpose(1, 2).reshape(batch * points, len(surface_names)),
        angles_deg=angles,
        surface_names=surface_names,
        batch_size=batch,
        points_per_batch=points,
    )
