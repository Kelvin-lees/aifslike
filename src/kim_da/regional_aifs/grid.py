from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RegionalGrid:
    """Limited-area regular grid metadata and helper tensors."""

    ny: int
    nx: int
    lat_min: float = 20.0
    lat_max: float = 52.0
    lon_min: float = 110.0
    lon_max: float = 150.0

    @property
    def shape(self) -> tuple[int, int]:
        return self.ny, self.nx

    @property
    def num_nodes(self) -> int:
        return self.ny * self.nx

    def latlon(self, device: torch.device | None = None) -> torch.Tensor:
        lat = torch.linspace(self.lat_min, self.lat_max, self.ny, device=device)
        lon = torch.linspace(self.lon_min, self.lon_max, self.nx, device=device)
        yy, xx = torch.meshgrid(lat, lon, indexing="ij")
        return torch.stack([yy, xx], dim=0)

    def static_features(self, device: torch.device | None = None) -> torch.Tensor:
        latlon = self.latlon(device=device)
        lat = torch.deg2rad(latlon[0])
        lon = torch.deg2rad(latlon[1])
        y = torch.linspace(-1.0, 1.0, self.ny, device=device)[:, None].expand(self.ny, self.nx)
        x = torch.linspace(-1.0, 1.0, self.nx, device=device)[None, :].expand(self.ny, self.nx)
        return torch.stack([torch.sin(lat), torch.cos(lat), torch.sin(lon), torch.cos(lon), y, x], dim=0)
