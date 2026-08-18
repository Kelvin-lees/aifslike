from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import torch
from torch import nn


@dataclass(frozen=True)
class GraphDefinition:
    """Explicit regional grid/mesh topology and geometric edge attributes."""

    grid_shape: tuple[int, int]
    mesh_shape: tuple[int, int]
    grid_to_mesh_edge_index: torch.Tensor
    grid_to_mesh_edge_attr: torch.Tensor
    mesh_edge_index: torch.Tensor
    mesh_edge_attr: torch.Tensor
    mesh_to_grid_edge_index: torch.Tensor
    mesh_to_grid_edge_attr: torch.Tensor

    @classmethod
    def regional_multiscale(
        cls,
        grid_shape: tuple[int, int],
        mesh_stride: int,
        mesh_levels: int,
    ) -> GraphDefinition:
        if mesh_stride < 1:
            raise ValueError("mesh_stride must be at least 1.")
        if mesh_levels < 1:
            raise ValueError("mesh_levels must be at least 1.")
        mesh_shape = (
            max(2, ceil(grid_shape[0] / mesh_stride)),
            max(2, ceil(grid_shape[1] / mesh_stride)),
        )
        g2m_index, g2m_attr = _bilinear_edges(grid_shape, mesh_shape)
        mesh_index, mesh_attr = _regular_grid_edges(
            mesh_shape,
            scales=tuple(2**level for level in range(mesh_levels)),
        )
        m2g_index = g2m_index.flip(0)
        m2g_attr = g2m_attr.clone()
        m2g_attr[:, :2].neg_()
        return cls(
            grid_shape=grid_shape,
            mesh_shape=mesh_shape,
            grid_to_mesh_edge_index=g2m_index,
            grid_to_mesh_edge_attr=g2m_attr,
            mesh_edge_index=mesh_index,
            mesh_edge_attr=mesh_attr,
            mesh_to_grid_edge_index=m2g_index,
            mesh_to_grid_edge_attr=m2g_attr,
        )


def _bilinear_edges(
    source_shape: tuple[int, int],
    target_shape: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Connect each source node to its bilinear neighbours on the target grid."""

    sy, sx = source_shape
    ty, tx = target_shape
    yy, xx = torch.meshgrid(torch.arange(sy), torch.arange(sx), indexing="ij")
    source = (yy * sx + xx).reshape(-1)
    fy = yy.to(torch.float32) * (ty - 1) / max(sy - 1, 1)
    fx = xx.to(torch.float32) * (tx - 1) / max(sx - 1, 1)
    y0 = fy.floor().to(torch.long)
    x0 = fx.floor().to(torch.long)
    y1 = (y0 + 1).clamp_max(ty - 1)
    x1 = (x0 + 1).clamp_max(tx - 1)

    edges: list[torch.Tensor] = []
    attrs: list[torch.Tensor] = []
    for y_target, wy in ((y0, 1.0 - (fy - y0)), (y1, fy - y0)):
        for x_target, wx in ((x0, 1.0 - (fx - x0)), (x1, fx - x0)):
            weight = (wy * wx).reshape(-1)
            keep = weight > 0
            target = (y_target * tx + x_target).reshape(-1)
            source_y = yy.reshape(-1).to(torch.float32) / max(sy - 1, 1)
            source_x = xx.reshape(-1).to(torch.float32) / max(sx - 1, 1)
            target_y = y_target.reshape(-1).to(torch.float32) / max(ty - 1, 1)
            target_x = x_target.reshape(-1).to(torch.float32) / max(tx - 1, 1)
            dy = target_y - source_y
            dx = target_x - source_x
            distance = torch.sqrt(dy.square() + dx.square())
            edges.append(torch.stack([source[keep], target[keep]], dim=0))
            attrs.append(torch.stack([dy[keep], dx[keep], distance[keep], weight[keep]], dim=1))
    return torch.cat(edges, dim=1), torch.cat(attrs, dim=0)


def _regular_grid_edges(
    shape: tuple[int, int],
    scales: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build directed eight-neighbour edges at one or more spatial scales."""

    ny, nx = shape
    yy, xx = torch.meshgrid(torch.arange(ny), torch.arange(nx), indexing="ij")
    max_scale = max(scales)
    edge_indices: list[torch.Tensor] = []
    edge_attrs: list[torch.Tensor] = []
    for scale in scales:
        for dy in (-scale, 0, scale):
            for dx in (-scale, 0, scale):
                if dy == 0 and dx == 0:
                    continue
                target_y = yy + dy
                target_x = xx + dx
                valid = (target_y >= 0) & (target_y < ny) & (target_x >= 0) & (target_x < nx)
                source = (yy[valid] * nx + xx[valid]).to(torch.long)
                target = (target_y[valid] * nx + target_x[valid]).to(torch.long)
                dy_norm = torch.full_like(source, dy / max(ny - 1, 1), dtype=torch.float32)
                dx_norm = torch.full_like(source, dx / max(nx - 1, 1), dtype=torch.float32)
                distance = torch.sqrt(dy_norm.square() + dx_norm.square())
                scale_attr = torch.full_like(source, scale / max_scale, dtype=torch.float32)
                edge_indices.append(torch.stack([source, target], dim=0))
                edge_attrs.append(torch.stack([dy_norm, dx_norm, distance, scale_attr], dim=1))
    return torch.cat(edge_indices, dim=1), torch.cat(edge_attrs, dim=0)


class GraphBuffers(nn.Module):
    """Move a graph definition with a model without storing topology in checkpoints."""

    def __init__(self, definition: GraphDefinition) -> None:
        super().__init__()
        self.grid_shape = definition.grid_shape
        self.mesh_shape = definition.mesh_shape
        for name in (
            "grid_to_mesh_edge_index",
            "grid_to_mesh_edge_attr",
            "mesh_edge_index",
            "mesh_edge_attr",
            "mesh_to_grid_edge_index",
            "mesh_to_grid_edge_attr",
        ):
            self.register_buffer(name, getattr(definition, name), persistent=False)


class GraphMapper(nn.Module):
    """Map source nodes to target nodes over an explicit bipartite graph."""

    def __init__(self, hidden: int, edge_features: int = 4, chunk_size: int = 65536) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.message = nn.Sequential(
            nn.Linear(hidden + edge_features, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.update = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU())

    def forward(
        self,
        source_nodes: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        target_nodes: int,
    ) -> torch.Tensor:
        if source_nodes.ndim != 3:
            raise ValueError("source_nodes must have shape [batch, nodes, hidden].")
        output = source_nodes.new_zeros((source_nodes.shape[0], target_nodes, source_nodes.shape[-1]))
        degree = source_nodes.new_zeros(target_nodes)
        for start in range(0, edge_index.shape[1], self.chunk_size):
            stop = min(start + self.chunk_size, edge_index.shape[1])
            source = edge_index[0, start:stop]
            target = edge_index[1, start:stop]
            attr = edge_attr[start:stop].to(dtype=source_nodes.dtype)
            expanded_attr = attr.unsqueeze(0).expand(source_nodes.shape[0], -1, -1)
            messages = self.message(torch.cat([source_nodes[:, source], expanded_attr], dim=-1))
            weights = attr[:, -1]
            output = output.index_add(1, target, messages * weights.view(1, -1, 1))
            degree = degree.index_add(0, target, weights)
        return self.update(output / degree.clamp_min(1e-6).view(1, -1, 1))


class GraphMessagePassingBlock(nn.Module):
    """Residual edge-conditioned message passing over explicit edge indices."""

    def __init__(self, hidden: int, edge_features: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.message = nn.Sequential(
            nn.Linear(2 * hidden + edge_features, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.update = nn.Sequential(
            nn.LayerNorm(2 * hidden),
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )

    def forward(
        self,
        nodes: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        normalized = self.norm(nodes)
        source, target = edge_index
        attr = edge_attr.to(dtype=nodes.dtype).unsqueeze(0).expand(nodes.shape[0], -1, -1)
        messages = self.message(
            torch.cat([normalized[:, source], normalized[:, target], attr], dim=-1)
        )
        aggregate = nodes.new_zeros(nodes.shape).index_add(1, target, messages)
        degree = nodes.new_zeros(nodes.shape[1]).index_add(
            0, target, torch.ones_like(target, dtype=nodes.dtype)
        )
        aggregate = aggregate / degree.clamp_min(1.0).view(1, -1, 1)
        return nodes + self.update(torch.cat([normalized, aggregate], dim=-1))
