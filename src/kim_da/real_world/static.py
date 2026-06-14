from __future__ import annotations

import torch

from .config import EastAsiaDomain


def static_features(
    domain: EastAsiaDomain,
    land_sea_mask: torch.Tensor | None = None,
    orography: torch.Tensor | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    lat, lon = domain.coordinates(device=device)
    yy, xx = torch.meshgrid(lat, lon, indexing="ij")
    lat_rad = torch.deg2rad(yy)
    lon_rad = torch.deg2rad(xx)
    y = torch.linspace(-1.0, 1.0, domain.ny, device=device)[:, None].expand(domain.ny, domain.nx)
    x = torch.linspace(-1.0, 1.0, domain.nx, device=device)[None, :].expand(domain.ny, domain.nx)
    if land_sea_mask is None:
        land_sea_mask = torch.zeros((domain.ny, domain.nx), device=device)
    else:
        land_sea_mask = land_sea_mask.to(device=device)
    if orography is None:
        orography = torch.zeros((domain.ny, domain.nx), device=device)
    else:
        orography = orography.to(device=device)
    return torch.stack(
        [
            torch.sin(lat_rad),
            torch.cos(lat_rad),
            torch.sin(lon_rad),
            torch.cos(lon_rad),
            y,
            x,
            land_sea_mask,
            orography,
        ],
        dim=0,
    )


def boundary_mask(
    domain: EastAsiaDomain,
    width: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    mask = torch.zeros((1, domain.ny, domain.nx), device=device, dtype=dtype)
    if width <= 0:
        return mask
    ramp = torch.linspace(1.0, 0.0, width, device=device, dtype=dtype)
    mask[:, :width, :] = torch.maximum(mask[:, :width, :], ramp[None, :, None])
    mask[:, -width:, :] = torch.maximum(mask[:, -width:, :], ramp.flip(0)[None, :, None])
    mask[:, :, :width] = torch.maximum(mask[:, :, :width], ramp[None, None, :])
    mask[:, :, -width:] = torch.maximum(mask[:, :, -width:], ramp.flip(0)[None, None, :])
    return mask
