from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .boundary import BoundaryProvider, resolve_boundary_provider
from .config import EastAsiaDomain, RealAtmosphereSpec
from .static import boundary_mask, static_features


def _groups(channels: int) -> int:
    return 8 if channels % 8 == 0 else 1


class PointwiseMLP(nn.Module):
    """MLP applied independently at every grid or mesh node."""

    def __init__(self, in_channels: int, hidden: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MeshGraphBlock(nn.Module):
    """Edge-conditioned message passing on an eight-neighbour regional mesh."""

    _DIRECTIONS = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )

    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(_groups(hidden), hidden)
        self.edge_mlp = PointwiseMLP(2 * hidden + 3, hidden, hidden)
        self.node_mlp = nn.Sequential(
            nn.GroupNorm(_groups(2 * hidden), 2 * hidden),
            nn.Conv2d(2 * hidden, hidden, kernel_size=1),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden, hidden, kernel_size=1),
        )

    @staticmethod
    def _neighbour(x: torch.Tensor, dy: int, dx: int) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, ny, nx = x.shape
        padded = F.pad(x, (1, 1, 1, 1))
        neighbour = padded[:, :, 1 + dy : 1 + dy + ny, 1 + dx : 1 + dx + nx]
        valid = x.new_ones((1, 1, ny, nx))
        if dy < 0:
            valid[:, :, : -dy] = 0
        elif dy > 0:
            valid[:, :, ny - dy :] = 0
        if dx < 0:
            valid[:, :, :, : -dx] = 0
        elif dx > 0:
            valid[:, :, :, nx - dx :] = 0
        return neighbour, valid

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        nodes_norm = self.norm(nodes)
        messages = torch.zeros_like(nodes)
        degree = nodes.new_zeros((1, 1, nodes.shape[-2], nodes.shape[-1]))
        for dy, dx in self._DIRECTIONS:
            neighbour, valid = self._neighbour(nodes_norm, dy, dx)
            distance = float((dx * dx + dy * dy) ** 0.5)
            edge = nodes.new_tensor((dx, dy, distance)).view(1, 3, 1, 1)
            edge = edge.expand(nodes.shape[0], -1, nodes.shape[-2], nodes.shape[-1])
            message_input = torch.cat([nodes_norm, neighbour, edge], dim=1)
            messages = messages + valid * self.edge_mlp(message_input)
            degree = degree + valid
        messages = messages / degree.clamp_min(1.0)
        return nodes + self.node_mlp(torch.cat([nodes_norm, messages], dim=1))


class MultiMeshProcessor(nn.Module):
    """AIFS-style processor exchanging messages on fine and coarse meshes."""

    def __init__(self, hidden: int, blocks: int, levels: int, dropout: float) -> None:
        super().__init__()
        if levels < 1:
            raise ValueError("mesh_levels must be at least 1.")
        if blocks < 1:
            raise ValueError("processor_blocks must be at least 1.")
        self.levels = levels
        blocks_per_level = [
            blocks // levels + (1 if level < blocks % levels else 0)
            for level in range(levels)
        ]
        self.blocks = nn.ModuleList(
            [
                nn.ModuleList(
                    [MeshGraphBlock(hidden, dropout) for _ in range(blocks_per_level[level])]
                )
                for level in range(levels)
            ]
        )
        self.down = nn.ModuleList(
            [PointwiseMLP(hidden, hidden, hidden) for _ in range(levels - 1)]
        )
        self.up = nn.ModuleList(
            [PointwiseMLP(2 * hidden, hidden, hidden) for _ in range(levels - 1)]
        )

    def forward(self, fine_mesh: torch.Tensor) -> torch.Tensor:
        meshes = [fine_mesh]
        for level in range(1, self.levels):
            coarse = F.avg_pool2d(meshes[-1], kernel_size=2, stride=2, ceil_mode=True)
            meshes.append(self.down[level - 1](coarse))

        for level in range(self.levels):
            for block in self.blocks[level]:
                meshes[level] = block(meshes[level])

        for level in range(self.levels - 2, -1, -1):
            coarse = F.interpolate(
                meshes[level + 1],
                size=meshes[level].shape[-2:],
                mode="bilinear",
                align_corners=True,
            )
            meshes[level] = meshes[level] + self.up[level](
                torch.cat([meshes[level], coarse], dim=1)
            )
        return meshes[0]


class RealRegionalAIFS(nn.Module):
    """Regional AIFS-style grid-to-mesh forecast model.

    The model encodes the regular atmospheric grid, transfers it to a compact
    regional mesh, performs edge-conditioned multi-mesh message passing, and
    decodes the mesh representation back to the regular grid. Inputs and outputs
    remain normalized tensors so the model can be used inside autograd 4D-Var.
    """

    architecture = "legacy_grid_mesh_gnn"

    def __init__(
        self,
        domain: EastAsiaDomain,
        spec: RealAtmosphereSpec,
        hidden: int = 96,
        processor_blocks: int = 8,
        dilation_cycle: tuple[int, ...] | None = None,
        dropout: float = 0.05,
        boundary_blend_width: int = 8,
        predict_increment: bool = True,
        mesh_stride: int = 4,
        mesh_levels: int = 2,
    ) -> None:
        super().__init__()
        del dilation_cycle  # Kept in the signature for old configuration compatibility.
        if mesh_stride < 1:
            raise ValueError("mesh_stride must be at least 1.")
        self.domain = domain
        self.spec = spec
        self.hidden = hidden
        self.boundary_blend_width = boundary_blend_width
        self.predict_increment = predict_increment
        self.mesh_stride = mesh_stride
        self.mesh_levels = mesh_levels
        self.static_channels = 8
        self.boundary_channels = spec.prognostic_channels
        self.register_buffer(
            "land_sea_mask",
            torch.zeros((domain.ny, domain.nx), dtype=torch.float32),
        )
        self.register_buffer(
            "orography",
            torch.zeros((domain.ny, domain.nx), dtype=torch.float32),
        )
        in_channels = (
            spec.history * spec.prognostic_channels
            + self.static_channels
            + self.boundary_channels
        )

        self.grid_encoder = PointwiseMLP(in_channels, hidden, hidden)
        self.grid_to_mesh = nn.Sequential(
            nn.Conv2d(
                hidden,
                hidden,
                kernel_size=mesh_stride,
                stride=mesh_stride,
                padding=mesh_stride // 2,
            ),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=1),
        )
        self.mesh_static_encoder = PointwiseMLP(self.static_channels, hidden, hidden)
        self.processor = MultiMeshProcessor(hidden, processor_blocks, mesh_levels, dropout)
        self.mesh_to_grid = PointwiseMLP(2 * hidden, hidden, hidden)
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
        expected = (self.spec.history, self.spec.prognostic_channels, self.domain.ny, self.domain.nx)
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

        # Future forcing is exposed only in the lateral boundary zone.
        boundary_features = mask * boundary + (1.0 - mask) * history[:, -1]
        features = torch.cat(
            [history.reshape(batch, hist * channels, ny, nx), static, boundary_features],
            dim=1,
        )
        grid_latent = self.grid_encoder(features)
        mesh = self.grid_to_mesh(grid_latent)
        mesh_static = F.interpolate(static, size=mesh.shape[-2:], mode="bilinear", align_corners=True)
        mesh = mesh + self.mesh_static_encoder(mesh_static)
        mesh = self.processor(mesh)
        decoded_mesh = F.interpolate(mesh, size=(ny, nx), mode="bilinear", align_corners=True)
        grid_latent = grid_latent + self.mesh_to_grid(torch.cat([grid_latent, decoded_mesh], dim=1))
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
        """Load `[land_sea_mask, normalized_orography]` from a dataset."""
        expected = (2, self.domain.ny, self.domain.nx)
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
                self.domain.ny,
                self.domain.nx,
            )
        provider = resolve_boundary_provider(boundaries, boundary_provider)
        states = []
        history = initial_history
        for step in range(steps):
            state = self(history, boundary=provider.for_step(step, history))
            states.append(state)
            history = torch.cat([history[:, 1:], state[:, None]], dim=1)
        return torch.stack(states, dim=1)
