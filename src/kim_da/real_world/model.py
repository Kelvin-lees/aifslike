from __future__ import annotations

import torch
from torch import nn

from .config import EastAsiaDomain, RealAtmosphereSpec
from .static import boundary_mask, static_features


class DilatedResidualBlock(nn.Module):
    def __init__(self, hidden: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8 if hidden % 8 == 0 else 1, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=dilation, dilation=dilation, padding_mode="replicate"),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden, hidden, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class RealRegionalAIFS(nn.Module):
    """Regional AIFS extension for real East Asia pressure-level analyses.

    The model consumes normalized history `[B, H, C, Y, X]`, optional normalized
    boundary target/forcing `[B, C, Y, X]`, and predicts the next normalized state.
    It keeps the architecture local enough for a 24 GB MacBook while exposing the
    same interfaces needed by autograd 4D-Var.
    """

    def __init__(
        self,
        domain: EastAsiaDomain,
        spec: RealAtmosphereSpec,
        hidden: int = 96,
        processor_blocks: int = 10,
        dilation_cycle: tuple[int, ...] = (1, 2, 4, 8),
        dropout: float = 0.05,
        boundary_blend_width: int = 8,
        predict_increment: bool = True,
    ) -> None:
        super().__init__()
        self.domain = domain
        self.spec = spec
        self.hidden = hidden
        self.boundary_blend_width = boundary_blend_width
        self.predict_increment = predict_increment
        self.static_channels = 6
        self.boundary_channels = spec.prognostic_channels
        in_channels = spec.history * spec.prognostic_channels + self.static_channels + self.boundary_channels

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=1),
        )
        self.processor = nn.Sequential(
            *[
                DilatedResidualBlock(hidden, dilation=dilation_cycle[i % len(dilation_cycle)], dropout=dropout)
                for i in range(processor_blocks)
            ]
        )
        self.decoder = nn.Sequential(
            nn.GroupNorm(8 if hidden % 8 == 0 else 1, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, spec.prognostic_channels, kernel_size=1),
        )

    def forward(self, history: torch.Tensor, boundary: torch.Tensor | None = None) -> torch.Tensor:
        if history.ndim != 5:
            raise ValueError("history must have shape [batch, history, channels, ny, nx].")
        batch, hist, channels, ny, nx = history.shape
        expected = (self.spec.history, self.spec.prognostic_channels, self.domain.ny, self.domain.nx)
        if (hist, channels, ny, nx) != expected:
            raise ValueError(f"Expected [*, {expected}], got {tuple(history.shape)}.")
        if boundary is None:
            boundary = history[:, -1]
        static = static_features(self.domain, device=history.device).to(history.dtype)
        static = static.unsqueeze(0).expand(batch, -1, -1, -1)
        features = torch.cat([history.reshape(batch, hist * channels, ny, nx), static, boundary], dim=1)
        raw = self.decoder(self.processor(self.encoder(features)))
        prediction = history[:, -1] + raw if self.predict_increment else raw
        if self.boundary_blend_width > 0:
            mask = boundary_mask(
                self.domain,
                self.boundary_blend_width,
                device=history.device,
                dtype=history.dtype,
            ).unsqueeze(0)
            prediction = mask * boundary + (1.0 - mask) * prediction
        return prediction

    def differentiable_rollout(
        self,
        initial_history: torch.Tensor,
        steps: int,
        boundaries: torch.Tensor | None = None,
    ) -> torch.Tensor:
        states = []
        history = initial_history
        for step in range(steps):
            boundary = None if boundaries is None else boundaries[:, step]
            state = self(history, boundary=boundary)
            states.append(state)
            history = torch.cat([history[:, 1:], state[:, None]], dim=1)
        return torch.stack(states, dim=1)

