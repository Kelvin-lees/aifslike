from __future__ import annotations

import torch
from torch import nn

from kim_da.graph import GraphBuffers, GraphDefinition, GraphMapper, GraphMessagePassingBlock

from .boundary import BoundaryProvider, resolve_boundary_provider
from .config import EastAsiaDomain, RealAtmosphereSpec
from .model import PointwiseMLP, _groups
from .static import boundary_mask, static_features


class ExplicitGraphRegionalAIFS(nn.Module):
    """Regional encoder-processor-decoder using explicit graph connectivity."""

    architecture = "explicit_graph_gnn"

    def __init__(
        self,
        domain: EastAsiaDomain,
        spec: RealAtmosphereSpec,
        hidden: int = 96,
        processor_blocks: int = 8,
        dropout: float = 0.05,
        boundary_blend_width: int = 8,
        predict_increment: bool = True,
        mesh_stride: int = 4,
        mesh_levels: int = 2,
    ) -> None:
        super().__init__()
        if processor_blocks < 1:
            raise ValueError("processor_blocks must be at least 1.")
        self.domain = domain
        self.spec = spec
        self.hidden = hidden
        self.boundary_blend_width = boundary_blend_width
        self.predict_increment = predict_increment
        self.mesh_stride = mesh_stride
        self.mesh_levels = mesh_levels
        self.static_channels = 8
        self.boundary_channels = spec.prognostic_channels
        self.register_buffer("land_sea_mask", torch.zeros(domain.shape, dtype=torch.float32))
        self.register_buffer("orography", torch.zeros(domain.shape, dtype=torch.float32))

        definition = GraphDefinition.regional_multiscale(domain.shape, mesh_stride, mesh_levels)
        self.graph = GraphBuffers(definition)
        in_channels = (
            spec.history * spec.prognostic_channels
            + self.static_channels
            + self.boundary_channels
        )
        self.grid_encoder = PointwiseMLP(in_channels, hidden, hidden)
        self.grid_to_mesh = GraphMapper(hidden)
        self.processor = nn.ModuleList(
            [GraphMessagePassingBlock(hidden, dropout=dropout) for _ in range(processor_blocks)]
        )
        self.mesh_to_grid = GraphMapper(hidden)
        self.grid_update = PointwiseMLP(2 * hidden, hidden, hidden)
        self.decoder = nn.Sequential(
            nn.GroupNorm(_groups(hidden), hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, spec.prognostic_channels, kernel_size=1),
        )

    def forward(self, history: torch.Tensor, boundary: torch.Tensor | None = None) -> torch.Tensor:
        if history.ndim != 5:
            raise ValueError("history must have shape [batch, history, channels, ny, nx].")
        batch, hist, channels, ny, nx = history.shape
        expected = (self.spec.history, self.spec.prognostic_channels, *self.domain.shape)
        if (hist, channels, ny, nx) != expected:
            raise ValueError(f"Expected [*, {expected}], got {tuple(history.shape)}.")

        static = static_features(
            self.domain,
            land_sea_mask=self.land_sea_mask,
            orography=self.orography,
            device=history.device,
        ).to(history.dtype)
        static = static.unsqueeze(0).expand(batch, -1, -1, -1)
        mask = boundary_mask(
            self.domain,
            self.boundary_blend_width,
            device=history.device,
            dtype=history.dtype,
        ).unsqueeze(0)
        if boundary is None:
            boundary = history[:, -1]
        if boundary.shape != history[:, -1].shape:
            raise ValueError(
                f"boundary must have shape {tuple(history[:, -1].shape)}, got {tuple(boundary.shape)}."
            )

        boundary_features = mask * boundary + (1.0 - mask) * history[:, -1]
        features = torch.cat(
            [history.reshape(batch, hist * channels, ny, nx), static, boundary_features], dim=1
        )
        encoded_grid = self.grid_encoder(features)
        grid_nodes = encoded_grid.flatten(2).transpose(1, 2)
        mesh_nodes = self.grid_to_mesh(
            grid_nodes,
            self.graph.grid_to_mesh_edge_index,
            self.graph.grid_to_mesh_edge_attr,
            self.graph.mesh_shape[0] * self.graph.mesh_shape[1],
        )
        for block in self.processor:
            mesh_nodes = block(mesh_nodes, self.graph.mesh_edge_index, self.graph.mesh_edge_attr)
        decoded_nodes = self.mesh_to_grid(
            mesh_nodes,
            self.graph.mesh_to_grid_edge_index,
            self.graph.mesh_to_grid_edge_attr,
            ny * nx,
        )
        decoded_grid = decoded_nodes.transpose(1, 2).reshape(batch, self.hidden, ny, nx)
        grid_latent = encoded_grid + self.grid_update(torch.cat([encoded_grid, decoded_grid], dim=1))
        raw = self.decoder(grid_latent)
        prediction = history[:, -1] + raw if self.predict_increment else raw
        if self.boundary_blend_width > 0:
            prediction = mask * boundary + (1.0 - mask) * prediction
        if "sst" in self.spec.surface_variables:
            sst_idx = self.spec.upper_air_channels + self.spec.surface_variables.index("sst")
            valid = torch.ones_like(prediction)
            valid[:, sst_idx] = 1.0 - self.land_sea_mask
            prediction = prediction * valid
        return prediction

    def set_static_fields(self, static: torch.Tensor) -> None:
        expected = (2, *self.domain.shape)
        if tuple(static.shape) != expected:
            raise ValueError(f"Expected static fields {expected}, got {tuple(static.shape)}.")
        self.land_sea_mask.copy_(static[0].to(self.land_sea_mask))
        self.orography.copy_(static[1].to(self.orography))

    def differentiable_rollout(
        self,
        initial_history: torch.Tensor,
        steps: int,
        boundaries: torch.Tensor | None = None,
        boundary_provider: BoundaryProvider | None = None,
    ) -> torch.Tensor:
        if steps < 0:
            raise ValueError("steps must be non-negative.")
        if steps == 0:
            return initial_history.new_empty(
                initial_history.shape[0],
                0,
                self.spec.prognostic_channels,
                *self.domain.shape,
            )
        provider = resolve_boundary_provider(boundaries, boundary_provider)
        states = []
        history = initial_history
        for step in range(steps):
            state = self(history, boundary=provider.for_step(step, history))
            states.append(state)
            history = torch.cat([history[:, 1:], state[:, None]], dim=1)
        return torch.stack(states, dim=1)
