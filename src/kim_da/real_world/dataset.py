from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import EastAsiaDomain, RealAtmosphereSpec


@dataclass
class NormalizationStats:
    mean: torch.Tensor
    std: torch.Tensor

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean.to(x.device)) / self.std.to(x.device).clamp_min(1e-6)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std.to(x.device).clamp_min(1e-6) + self.mean.to(x.device)

    @classmethod
    def from_npz(cls, path: str | Path) -> "NormalizationStats":
        data = np.load(path)
        return cls(
            mean=torch.as_tensor(data["mean"], dtype=torch.float32)[:, None, None],
            std=torch.as_tensor(data["std"], dtype=torch.float32)[:, None, None],
        )

    def save_npz(self, path: str | Path) -> None:
        np.savez(path, mean=self.mean[:, 0, 0].cpu().numpy(), std=self.std[:, 0, 0].cpu().numpy())


class AnalysisDataset(Dataset[dict[str, torch.Tensor]]):
    """NetCDF/Zarr analysis dataset for real East Asia regional training.

    Expected dimensions are time, level, latitude, longitude for upper-air
    variables and time, latitude, longitude for surface variables. Variable names
    follow the spec, but can be remapped with `variable_aliases`.
    """

    def __init__(
        self,
        path: str | Path,
        domain: EastAsiaDomain,
        spec: RealAtmosphereSpec,
        stats: NormalizationStats | None = None,
        variable_aliases: dict[str, str] | None = None,
        target_offset: int = 1,
        engine: str | None = None,
        interpolate_to_domain: bool = True,
    ) -> None:
        self.path = Path(path)
        self.domain = domain
        self.spec = spec
        self.stats = stats
        self.variable_aliases = variable_aliases or {}
        self.target_offset = target_offset
        self.interpolate_to_domain = interpolate_to_domain
        self.ds = self._open_dataset(engine)
        self.ds = self._subset_domain(self.ds)
        self.times = self.ds["time"].values
        min_length = spec.history + target_offset
        if len(self.times) < min_length:
            raise ValueError(f"Need at least {min_length} time steps, got {len(self.times)}.")

    def _open_dataset(self, engine: str | None) -> Any:
        try:
            import xarray as xr
        except ImportError as exc:
            raise ImportError("Install real-data dependencies: pip install -e '.[real-data]'") from exc
        if self.path.suffix in {".zarr", ".zr"}:
            return xr.open_zarr(self.path)
        return xr.open_dataset(self.path, engine=engine)

    def _subset_domain(self, ds: Any) -> Any:
        lat_name = "latitude" if "latitude" in ds.coords else "lat"
        lon_name = "longitude" if "longitude" in ds.coords else "lon"
        lat = ds[lat_name]
        lat_slice = slice(self.domain.lat_min, self.domain.lat_max)
        if lat[0] > lat[-1]:
            lat_slice = slice(self.domain.lat_max, self.domain.lat_min)
        ds = ds.sel(
            {
                lat_name: lat_slice,
                lon_name: slice(self.domain.lon_min, self.domain.lon_max),
            }
        )
        if ds[lat_name][0] > ds[lat_name][-1]:
            ds = ds.sortby(lat_name)
        if self.interpolate_to_domain:
            import numpy as np

            target_lat = np.linspace(self.domain.lat_min, self.domain.lat_max, self.domain.ny)
            target_lon = np.linspace(self.domain.lon_min, self.domain.lon_max, self.domain.nx)
            ds = ds.interp({lat_name: target_lat, lon_name: target_lon})
        return ds

    def __len__(self) -> int:
        return len(self.times) - self.spec.history - self.target_offset + 1

    def _name(self, variable: str) -> str:
        return self.variable_aliases.get(variable, variable)

    def _read_state(self, time_index: int) -> torch.Tensor:
        arrays: list[np.ndarray] = []
        time_sel = {"time": self.times[time_index]}
        level_name = "level" if "level" in self.ds.coords else "pressure_level"

        for var in self.spec.upper_air_variables:
            da = self.ds[self._name(var)].sel(time_sel)
            da = da.sel({level_name: list(self.spec.pressure_levels_hpa)})
            arrays.append(np.asarray(da.values, dtype=np.float32))
        for var in self.spec.surface_variables:
            da = self.ds[self._name(var)].sel(time_sel)
            arrays.append(np.asarray(da.values, dtype=np.float32)[None, ...])
        state = torch.from_numpy(np.concatenate(arrays, axis=0))
        if self.stats is not None:
            state = self.stats.normalize(state)
        return state

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        history = [self._read_state(index + offset) for offset in range(self.spec.history)]
        target = self._read_state(index + self.spec.history + self.target_offset - 1)
        boundary = target.clone()
        return {
            "history": torch.stack(history, dim=0),
            "target": target,
            "boundary": boundary,
        }


def estimate_stats(dataset: AnalysisDataset, samples: int = 64) -> NormalizationStats:
    count = min(samples, len(dataset))
    if count <= 0:
        raise ValueError("Cannot estimate statistics from an empty dataset.")
    indices = np.linspace(0, len(dataset) - 1, count, dtype=int)
    total: torch.Tensor | None = None
    total_sq: torch.Tensor | None = None
    pixels = 0
    for idx in indices:
        state = dataset[idx]["target"]
        flat = state.reshape(state.shape[0], -1)
        total = flat.sum(dim=1) if total is None else total + flat.sum(dim=1)
        total_sq = (flat**2).sum(dim=1) if total_sq is None else total_sq + (flat**2).sum(dim=1)
        pixels += flat.shape[1]
    assert total is not None and total_sq is not None
    mean = total / pixels
    var = (total_sq / pixels - mean**2).clamp_min(1e-8)
    return NormalizationStats(mean=mean[:, None, None], std=torch.sqrt(var)[:, None, None])
