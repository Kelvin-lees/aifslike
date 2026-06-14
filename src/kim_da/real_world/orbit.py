"""Analytical LEO and GEO satellite observation simulator.

Generates realistic spatial/temporal sampling patterns for OSE without requiring
TLE/SGP4. Uses simplified spherical-Earth, circular-orbit assumptions:

- LEO sub-satellite track: closed-form from inclination + period
- Earth rotation accounted for (longitude precession)
- Cross-track scan: great-circle FOV placement around sub-satellite point
- GEO: static visible disk + regular grid

Accuracy is ~1-2 degrees in lat/lon — sufficient to expose realistic sampling
gaps and orbit-induced coverage variation. Replace with pyorbital SGP4 in
Scope B for sub-degree precision.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

EARTH_RADIUS_KM = 6371.0
EARTH_ROT_RAD_PER_MIN = 2.0 * math.pi / (24.0 * 60.0)


@dataclass(frozen=True)
class LEOOrbitConfig:
    """Analytical LEO orbit parameters."""
    name: str
    altitude_km: float
    inclination_deg: float
    period_min: float
    swath_km: float
    n_fovs: int
    scan_period_s: float
    epoch_lon_deg: float = 0.0  # ascending-node longitude at t=0
    instrument: str = ""        # channel-set key for use with radiance operator


@dataclass(frozen=True)
class GEOConfig:
    """GEO satellite observation grid config."""
    name: str
    sub_satellite_lon_deg: float
    sub_satellite_lat_deg: float = 0.0
    grid_spacing_deg: float = 2.0
    altitude_km: float = 35786.0
    instrument: str = ""


def sub_satellite_point(cfg: LEOOrbitConfig, t_min: float) -> tuple[float, float]:
    """Sub-satellite lat/lon (deg) at minutes-from-epoch t."""
    i = math.radians(cfg.inclination_deg)
    omega = 2.0 * math.pi / cfg.period_min
    u = omega * t_min

    lat = math.degrees(math.asin(math.sin(i) * math.sin(u)))
    dlon_orbit = math.atan2(math.cos(i) * math.sin(u), math.cos(u))
    lon_rad = math.radians(cfg.epoch_lon_deg) + dlon_orbit - EARTH_ROT_RAD_PER_MIN * t_min
    lon = ((math.degrees(lon_rad) + 180.0) % 360.0) - 180.0
    return lat, lon


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _destination(lat: float, lon: float, bearing_deg: float, distance_km: float
                 ) -> tuple[float, float]:
    delta = distance_km / EARTH_RADIUS_KM
    b = math.radians(bearing_deg)
    p1 = math.radians(lat)
    l1 = math.radians(lon)
    p2 = math.asin(math.sin(p1) * math.cos(delta) +
                   math.cos(p1) * math.sin(delta) * math.cos(b))
    l2 = l1 + math.atan2(math.sin(b) * math.sin(delta) * math.cos(p1),
                         math.cos(delta) - math.sin(p1) * math.sin(p2))
    return math.degrees(p2), ((math.degrees(l2) + 180.0) % 360.0) - 180.0


def along_track_bearing(cfg: LEOOrbitConfig, t_min: float, dt_min: float = 0.05) -> float:
    lat0, lon0 = sub_satellite_point(cfg, t_min)
    lat1, lon1 = sub_satellite_point(cfg, t_min + dt_min)
    return _bearing_deg(lat0, lon0, lat1, lon1)


def generate_scan_line(cfg: LEOOrbitConfig, t_min: float) -> np.ndarray:
    """Generate FOV lat/lon for one cross-track scan at time t. Shape: [n_fovs, 2]."""
    lat_s, lon_s = sub_satellite_point(cfg, t_min)
    along = along_track_bearing(cfg, t_min)
    cross_right = (along + 90.0) % 360.0

    half = cfg.swath_km / 2.0
    distances = np.linspace(-half, half, cfg.n_fovs)
    points = np.zeros((cfg.n_fovs, 2), dtype=np.float64)
    for k, d in enumerate(distances):
        bearing = cross_right if d >= 0 else (cross_right + 180.0) % 360.0
        points[k, 0], points[k, 1] = _destination(lat_s, lon_s, bearing, abs(d))
    return points


def simulate_leo_window(
    cfg: LEOOrbitConfig,
    t_start_min: float,
    t_end_min: float,
    domain_bounds: tuple[float, float, float, float],
    scan_dt_min: float | None = None,
) -> list[tuple[float, np.ndarray]]:
    """Simulate one LEO sensor over a time window.

    Returns list of (t_min, latlon_arr[N,2]) for each scan time that has at least
    one FOV inside the domain. Domain bounds: (lat_min, lat_max, lon_min, lon_max).
    """
    if scan_dt_min is None:
        scan_dt_min = max(cfg.scan_period_s / 60.0, 1.0)  # cap density at 1/min

    lat_min, lat_max, lon_min, lon_max = domain_bounds
    out: list[tuple[float, np.ndarray]] = []
    t = t_start_min
    while t <= t_end_min:
        line = generate_scan_line(cfg, t)
        mask = (
            (line[:, 0] >= lat_min) & (line[:, 0] <= lat_max) &
            (line[:, 1] >= lon_min) & (line[:, 1] <= lon_max)
        )
        if mask.any():
            out.append((t, line[mask]))
        t += scan_dt_min
    return out


def simulate_geo_grid(
    cfg: GEOConfig,
    domain_bounds: tuple[float, float, float, float],
) -> np.ndarray:
    """Static visible obs grid for a GEO satellite within domain. Shape: [N, 2]."""
    lat_min, lat_max, lon_min, lon_max = domain_bounds
    lats = np.arange(lat_min, lat_max + 1e-6, cfg.grid_spacing_deg)
    lons = np.arange(lon_min, lon_max + 1e-6, cfg.grid_spacing_deg)
    grid = np.stack(np.meshgrid(lats, lons, indexing="ij"), axis=-1).reshape(-1, 2)

    phi_s = math.radians(cfg.sub_satellite_lat_deg)
    lam_s = math.radians(cfg.sub_satellite_lon_deg)
    cos_c = (
        math.sin(phi_s) * np.sin(np.radians(grid[:, 0])) +
        math.cos(phi_s) * np.cos(np.radians(grid[:, 0])) *
        np.cos(np.radians(grid[:, 1]) - lam_s)
    )
    visible = cos_c > 0.15  # zenith < ~81°
    return grid[visible]


LEO_PRESETS: dict[str, LEOOrbitConfig] = {
    "noaa19_amsua": LEOOrbitConfig(
        name="NOAA-19 AMSU-A",
        altitude_km=833.0, inclination_deg=98.7, period_min=101.6,
        swath_km=2200.0, n_fovs=30, scan_period_s=8.0,
        epoch_lon_deg=0.0, instrument="amsua",
    ),
    "metopb_mhs": LEOOrbitConfig(
        name="METOP-B MHS",
        altitude_km=817.0, inclination_deg=98.7, period_min=101.4,
        swath_km=2200.0, n_fovs=90, scan_period_s=2.67,
        epoch_lon_deg=140.0, instrument="mhs",
    ),
    "metopa_iasi": LEOOrbitConfig(
        name="METOP-A IASI",
        altitude_km=817.0, inclination_deg=98.7, period_min=101.4,
        swath_km=2200.0, n_fovs=30, scan_period_s=8.0,
        epoch_lon_deg=60.0, instrument="iasi_temperature",
    ),
}

GEO_PRESETS: dict[str, GEOConfig] = {
    "gk2a": GEOConfig(
        name="GK2A AMI",
        sub_satellite_lon_deg=128.2,
        grid_spacing_deg=2.0,
        instrument="gk2a_wv",
    ),
    "himawari9": GEOConfig(
        name="Himawari-9 AHI",
        sub_satellite_lon_deg=140.7,
        grid_spacing_deg=2.0,
        instrument="gk2a_wv",  # same WV proxy channels
    ),
}
