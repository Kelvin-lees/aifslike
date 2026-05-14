from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class EastAsiaDomain:
    name: str = "east_asia_0p25"
    lat_min: float = 15.0
    lat_max: float = 60.0
    lon_min: float = 90.0
    lon_max: float = 170.0
    dlat: float = 0.25
    dlon: float = 0.25

    @property
    def ny(self) -> int:
        return int(round((self.lat_max - self.lat_min) / self.dlat)) + 1

    @property
    def nx(self) -> int:
        return int(round((self.lon_max - self.lon_min) / self.dlon)) + 1

    @property
    def shape(self) -> tuple[int, int]:
        return self.ny, self.nx

    def coordinates(self, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        lat = torch.linspace(self.lat_min, self.lat_max, self.ny, device=device)
        lon = torch.linspace(self.lon_min, self.lon_max, self.nx, device=device)
        return lat, lon


@dataclass(frozen=True)
class RealAtmosphereSpec:
    pressure_levels_hpa: tuple[int, ...]
    upper_air_variables: tuple[str, ...]
    surface_variables: tuple[str, ...]
    history: int = 2
    dt_hours: int = 6

    @property
    def upper_air_channels(self) -> int:
        return len(self.upper_air_variables) * len(self.pressure_levels_hpa)

    @property
    def surface_channels(self) -> int:
        return len(self.surface_variables)

    @property
    def prognostic_channels(self) -> int:
        return self.upper_air_channels + self.surface_channels

    def channel_names(self) -> list[str]:
        names: list[str] = []
        for var in self.upper_air_variables:
            names.extend([f"{var}{level}" for level in self.pressure_levels_hpa])
        names.extend(self.surface_variables)
        return names

    def pressure_index(self, variable: str, level_hpa: int) -> int:
        var_offset = self.upper_air_variables.index(variable) * len(self.pressure_levels_hpa)
        return var_offset + self.pressure_levels_hpa.index(level_hpa)


def east_asia_025_spec() -> tuple[EastAsiaDomain, RealAtmosphereSpec]:
    return (
        EastAsiaDomain(),
        RealAtmosphereSpec(
            pressure_levels_hpa=(1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50),
            upper_air_variables=("z", "t", "q", "u", "v"),
            surface_variables=("t2m", "d2m", "u10", "v10", "msl", "sp", "tcwv", "sst"),
        ),
    )

