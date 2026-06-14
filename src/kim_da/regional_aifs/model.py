from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .grid import RegionalGrid


class ConvMessageBlock(nn.Module):
    """Local message-passing block using a stencil convolution."""

    def __init__(self, hidden: int, layers: int = 2) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        for _ in range(layers):
            blocks.extend(
                [
                    nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, padding_mode="replicate"),
                    nn.GELU(),
                    nn.Conv2d(hidden, hidden, kernel_size=1),
                ]
            )
        self.net = nn.Sequential(*blocks)
        self.norm = nn.GroupNorm(num_groups=8 if hidden % 8 == 0 else 1, num_channels=hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.net(x))


class RegionalAIFS(nn.Module):
    """Small regional AIFS-like model for MacBook-scale experiments.

    Input shape is `[batch, history, variables, ny, nx]`. The model predicts the
    next state with shape `[batch, variables, ny, nx]`.
    """

    def __init__(
        self,
        grid: RegionalGrid,
        variables: int,
        history: int = 2,
        hidden: int = 64,
        message_passing_steps: int = 4,
        processor_layers: int = 2,
    ) -> None:
        super().__init__()
        self.grid = grid
        self.variables = variables
        self.history = history
        self.static_channels = 6
        input_channels = variables * history + self.static_channels

        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=1),
        )
        self.processor = nn.ModuleList(
            [ConvMessageBlock(hidden, layers=processor_layers) for _ in range(message_passing_steps)]
        )
        self.decoder = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, variables, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError("Expected input shape [batch, history, variables, ny, nx].")
        batch, history, variables, ny, nx = x.shape
        if (history, variables, ny, nx) != (self.history, self.variables, self.grid.ny, self.grid.nx):
            raise ValueError(
                f"Expected [*, {self.history}, {self.variables}, {self.grid.ny}, {self.grid.nx}], "
                f"got {tuple(x.shape)}."
            )

        static = self.grid.static_features(device=x.device).unsqueeze(0).expand(batch, -1, -1, -1)
        features = torch.cat([x.reshape(batch, history * variables, ny, nx), static], dim=1)
        h = self.encoder(features)
        for block in self.processor:
            h = block(h)
        increment = self.decoder(h)
        return x[:, -1] + increment

    @torch.no_grad()
    def rollout(self, initial_history: torch.Tensor, steps: int) -> torch.Tensor:
        states = []
        history = initial_history
        for _ in range(steps):
            next_state = self(history)
            states.append(next_state)
            history = torch.cat([history[:, 1:], next_state[:, None]], dim=1)
        return torch.stack(states, dim=1)

    def differentiable_rollout(self, initial_history: torch.Tensor, steps: int) -> torch.Tensor:
        if steps < 0:
            raise ValueError("steps must be non-negative.")
        if steps == 0:
            return initial_history.new_empty(
                initial_history.shape[0],
                0,
                self.variables,
                self.grid.ny,
                self.grid.nx,
            )
        states = []
        history = initial_history
        for _ in range(steps):
            next_state = self(history)
            states.append(next_state)
            history = torch.cat([history[:, 1:], next_state[:, None]], dim=1)
        return torch.stack(states, dim=1)


def smooth_boundary_tendency(x: torch.Tensor, width: int = 4) -> torch.Tensor:
    """A weak sponge tendency useful for limited-area toy runs."""

    if width <= 0:
        return torch.zeros_like(x)
    mask = torch.zeros_like(x[:, :1])
    ramp_y = torch.linspace(1.0, 0.0, width, device=x.device).view(1, 1, width, 1)
    ramp_x = torch.linspace(1.0, 0.0, width, device=x.device).view(1, 1, 1, width)
    mask[:, :, :width, :] = torch.maximum(mask[:, :, :width, :], ramp_y)
    mask[:, :, -width:, :] = torch.maximum(mask[:, :, -width:, :], ramp_y.flip(2))
    mask[:, :, :, :width] = torch.maximum(mask[:, :, :, :width], ramp_x)
    mask[:, :, :, -width:] = torch.maximum(mask[:, :, :, -width:], ramp_x.flip(3))
    smoothed = F.avg_pool2d(x, kernel_size=5, stride=1, padding=2)
    return mask * (smoothed - x)
