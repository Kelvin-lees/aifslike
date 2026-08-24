from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class BackgroundErrorTransform(nn.Module, ABC):
    """Square-root background covariance mapping ``delta_x = L v``."""

    kind: str

    @abstractmethod
    def forward(self, control: torch.Tensor) -> torch.Tensor:
        """Map a unit-variance control variable to a normalized-state increment."""

    def metadata(self) -> dict[str, Any]:
        return {"type": self.kind}


class DiagonalBackgroundErrorTransform(BackgroundErrorTransform):
    """Independent per-channel background errors."""

    kind = "diagonal"

    def __init__(self, standard_deviation: torch.Tensor) -> None:
        super().__init__()
        if standard_deviation.ndim not in {1, 3}:
            raise ValueError("standard_deviation must have shape [channels] or [channels, 1, 1].")
        std = standard_deviation.reshape(-1, 1, 1).float()
        if not torch.isfinite(std).all() or torch.any(std <= 0):
            raise ValueError("standard_deviation must be finite and strictly positive.")
        self.register_buffer("standard_deviation", std)

    def forward(self, control: torch.Tensor) -> torch.Tensor:
        if control.shape[-3] != self.standard_deviation.shape[0]:
            raise ValueError("Control channel count does not match the diagonal transform.")
        return control * self.standard_deviation.to(control)

    def metadata(self) -> dict[str, Any]:
        std = self.standard_deviation.detach().cpu()
        return {
            "type": self.kind,
            "standard_deviation_min": float(std.min()),
            "standard_deviation_median": float(std.median()),
            "standard_deviation_max": float(std.max()),
        }


def _gaussian_weights(sigma: float, radius: int, dtype: torch.dtype) -> torch.Tensor:
    if sigma <= 1e-6:
        weights = torch.zeros(2 * radius + 1, dtype=dtype)
        weights[radius] = 1.0
        return weights
    offsets = torch.arange(-radius, radius + 1, dtype=dtype)
    weights = torch.exp(-0.5 * (offsets / sigma) ** 2)
    # L2 normalization makes white-control variance approximately one after filtering.
    return weights / torch.sqrt(torch.sum(weights.square())).clamp_min(1e-12)


class ForecastErrorBackgroundTransform(BackgroundErrorTransform):
    """Empirical channel covariance plus separable horizontal correlations."""

    kind = "forecast_error"

    def __init__(
        self,
        standard_deviation: torch.Tensor,
        channel_correlation: torch.Tensor,
        horizontal_sigma_grid: torch.Tensor | float,
        standard_deviation_scale: float = 1.0,
        max_horizontal_radius: int = 12,
        jitter: float = 1e-5,
        active_channels: list[int] | None = None,
    ) -> None:
        super().__init__()
        std = standard_deviation.reshape(-1).float() * standard_deviation_scale
        correlation = channel_correlation.float().clone()
        channels = std.numel()
        if correlation.shape != (channels, channels):
            raise ValueError(
                f"channel_correlation must have shape {(channels, channels)}, "
                f"got {tuple(correlation.shape)}."
            )
        if not torch.isfinite(std).all() or torch.any(std <= 0):
            raise ValueError("Forecast-error standard deviations must be finite and positive.")
        if not torch.isfinite(correlation).all():
            raise ValueError("channel_correlation contains non-finite values.")
        if standard_deviation_scale <= 0:
            raise ValueError("standard_deviation_scale must be positive.")

        correlation = 0.5 * (correlation + correlation.T)
        correlation.fill_diagonal_(1.0)
        if active_channels is not None:
            active = sorted(set(active_channels))
            if not active or active[0] < 0 or active[-1] >= channels:
                raise ValueError("active_channels must contain valid channel indices.")
            restricted = torch.eye(channels, dtype=correlation.dtype)
            active_tensor = torch.tensor(active, dtype=torch.long)
            restricted[active_tensor[:, None], active_tensor[None, :]] = correlation[
                active_tensor[:, None], active_tensor[None, :]
            ]
            correlation = restricted
            self.active_channel_count = len(active)
        else:
            self.active_channel_count = channels
        eigenvalues, eigenvectors = torch.linalg.eigh(correlation)
        eigenvalues = eigenvalues.clamp_min(jitter)
        correlation = (eigenvectors * eigenvalues.unsqueeze(0)) @ eigenvectors.T
        diagonal = torch.sqrt(torch.diag(correlation)).clamp_min(1e-6)
        correlation = correlation / diagonal[:, None] / diagonal[None, :]
        factor = torch.linalg.cholesky(correlation + jitter * torch.eye(channels))

        sigma = torch.as_tensor(horizontal_sigma_grid, dtype=torch.float32).reshape(-1)
        if sigma.numel() == 1:
            sigma = sigma.expand(channels).clone()
        if sigma.numel() != channels:
            raise ValueError(
                "horizontal_sigma_grid must be scalar or contain one value per channel."
            )
        if not torch.isfinite(sigma).all() or torch.any(sigma < 0):
            raise ValueError("horizontal_sigma_grid must be finite and non-negative.")
        radius = min(max_horizontal_radius, max(0, int(torch.ceil(3.0 * sigma.max()).item())))
        kernels = torch.stack(
            [_gaussian_weights(float(value), radius, std.dtype) for value in sigma]
        )

        self.radius = radius
        self.register_buffer("standard_deviation", std.reshape(-1, 1, 1))
        self.register_buffer("channel_factor", factor)
        self.register_buffer("horizontal_sigma_grid", sigma)
        self.register_buffer("horizontal_kernel", kernels.reshape(channels, 1, 1, -1))

    @classmethod
    def from_npz(
        cls,
        path: str | Path,
        standard_deviation_scale: float = 1.0,
        horizontal_sigma_grid: float | None = None,
        active_channels: list[int] | None = None,
    ) -> "ForecastErrorBackgroundTransform":
        data = np.load(path)
        required = {"standard_deviation", "channel_correlation", "horizontal_sigma_grid"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"Forecast-error statistics are missing keys: {sorted(missing)}.")
        sigma: np.ndarray | float = data["horizontal_sigma_grid"]
        if horizontal_sigma_grid is not None:
            sigma = horizontal_sigma_grid
        return cls(
            torch.as_tensor(data["standard_deviation"]),
            torch.as_tensor(data["channel_correlation"]),
            torch.as_tensor(sigma),
            standard_deviation_scale=standard_deviation_scale,
            active_channels=active_channels,
        )

    def _horizontal_filter(self, control: torch.Tensor) -> torch.Tensor:
        if self.radius == 0:
            return control
        channels = control.shape[1]
        radius = self.radius
        pad_mode = "reflect" if min(control.shape[-2:]) > radius else "replicate"
        kernel_x = self.horizontal_kernel.to(control)
        filtered = F.conv2d(
            F.pad(control, (radius, radius, 0, 0), mode=pad_mode),
            kernel_x,
            groups=channels,
        )
        kernel_y = kernel_x.transpose(-1, -2)
        return F.conv2d(
            F.pad(filtered, (0, 0, radius, radius), mode=pad_mode),
            kernel_y,
            groups=channels,
        )

    def forward(self, control: torch.Tensor) -> torch.Tensor:
        if control.ndim != 4:
            raise ValueError("control must have shape [batch, channels, ny, nx].")
        if control.shape[1] != self.standard_deviation.shape[0]:
            raise ValueError("Control channel count does not match forecast-error statistics.")
        smoothed = self._horizontal_filter(control)
        correlated = torch.einsum("ij,bjyx->biyx", self.channel_factor.to(control), smoothed)
        return correlated * self.standard_deviation.to(control)

    def metadata(self) -> dict[str, Any]:
        std = self.standard_deviation.detach().cpu()
        sigma = self.horizontal_sigma_grid.detach().cpu()
        return {
            "type": self.kind,
            "standard_deviation_min": float(std.min()),
            "standard_deviation_median": float(std.median()),
            "standard_deviation_max": float(std.max()),
            "horizontal_sigma_grid_min": float(sigma.min()),
            "horizontal_sigma_grid_median": float(sigma.median()),
            "horizontal_sigma_grid_max": float(sigma.max()),
            "horizontal_radius_grid": self.radius,
            "active_channel_count": self.active_channel_count,
        }


def estimate_forecast_error_statistics(
    errors: Iterable[torch.Tensor],
    spatial_stride: int = 4,
    correlation_shrinkage: float = 0.1,
    minimum_standard_deviation: float = 1e-3,
) -> dict[str, np.ndarray]:
    """Estimate normalized-state covariance information from forecast-minus-analysis fields."""
    if spatial_stride < 1:
        raise ValueError("spatial_stride must be positive.")
    if not 0.0 <= correlation_shrinkage <= 1.0:
        raise ValueError("correlation_shrinkage must be in [0, 1].")

    sampled: list[torch.Tensor] = []
    lag_correlations: list[torch.Tensor] = []
    expected_channels: int | None = None
    for error in errors:
        field = torch.as_tensor(error, dtype=torch.float64).cpu()
        if field.ndim != 3:
            raise ValueError("Each forecast error must have shape [channels, ny, nx].")
        if expected_channels is None:
            expected_channels = field.shape[0]
        elif field.shape[0] != expected_channels:
            raise ValueError("All forecast-error fields must have the same channel count.")
        if not torch.isfinite(field).all():
            raise ValueError("Forecast-error fields must be finite.")
        sampled.append(field[:, ::spatial_stride, ::spatial_stride].flatten(1))

        anomaly = field - field.mean(dim=(-2, -1), keepdim=True)
        left, right = anomaly[:, :, :-1], anomaly[:, :, 1:]
        lower, upper = anomaly[:, :-1, :], anomaly[:, 1:, :]
        rho_x = torch.sum(left * right, dim=(-2, -1)) / torch.sqrt(
            torch.sum(left.square(), dim=(-2, -1))
            * torch.sum(right.square(), dim=(-2, -1))
        ).clamp_min(1e-12)
        rho_y = torch.sum(lower * upper, dim=(-2, -1)) / torch.sqrt(
            torch.sum(lower.square(), dim=(-2, -1))
            * torch.sum(upper.square(), dim=(-2, -1))
        ).clamp_min(1e-12)
        lag_correlations.append(0.5 * (rho_x + rho_y))

    if not sampled:
        raise ValueError("At least one forecast-error field is required.")
    points = torch.cat(sampled, dim=1)
    centered = points - points.mean(dim=1, keepdim=True)
    denominator = max(points.shape[1] - 1, 1)
    covariance = centered @ centered.T / denominator
    standard_deviation = torch.sqrt(torch.diag(covariance).clamp_min(minimum_standard_deviation**2))
    correlation = covariance / standard_deviation[:, None] / standard_deviation[None, :]
    correlation = correlation.clamp(-1.0, 1.0)
    identity = torch.eye(correlation.shape[0], dtype=correlation.dtype)
    correlation = (1.0 - correlation_shrinkage) * correlation + correlation_shrinkage * identity
    correlation = 0.5 * (correlation + correlation.T)
    correlation.fill_diagonal_(1.0)

    rho = torch.stack(lag_correlations).median(dim=0).values.clamp(0.0, 0.98)
    horizontal_sigma = torch.zeros_like(rho)
    correlated = rho > 0.05
    horizontal_sigma[correlated] = 1.0 / torch.sqrt(-4.0 * torch.log(rho[correlated]))
    horizontal_sigma = horizontal_sigma.clamp(0.0, 8.0)
    return {
        "standard_deviation": standard_deviation.float().numpy(),
        "channel_correlation": correlation.float().numpy(),
        "horizontal_sigma_grid": horizontal_sigma.float().numpy(),
        "lag_one_correlation": rho.float().numpy(),
        "sampled_point_count": np.asarray(points.shape[1], dtype=np.int64),
    }
