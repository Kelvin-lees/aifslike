from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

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

    `path` may be a single dataset or a sequence of datasets (e.g. one zarr per
    year). Multiple datasets are concatenated along time, sorted, and de-duplicated.
    Training pairs are only formed within contiguous runs at the data's native
    time step, so gaps between years (or partial-year coverage) never produce a
    physically meaningless (history, target) pair.
    """

    def __init__(
        self,
        path: str | Path | Sequence[str | Path],
        domain: EastAsiaDomain,
        spec: RealAtmosphereSpec,
        stats: NormalizationStats | None = None,
        variable_aliases: dict[str, str] | None = None,
        target_offset: int = 1,
        engine: str | None = None,
        interpolate_to_domain: bool = True,
    ) -> None:
        if isinstance(path, (str, Path)):
            self.paths = [Path(path)]
        else:
            self.paths = [Path(p) for p in path]
        if not self.paths:
            raise ValueError("AnalysisDataset requires at least one dataset path.")
        self.path = self.paths[0]  # backwards-compatible attribute
        self.domain = domain
        self.spec = spec
        self.stats = stats
        self.variable_aliases = variable_aliases or {}
        self.target_offset = target_offset
        self.interpolate_to_domain = interpolate_to_domain
        self.ds = self._open_dataset(engine)
        self.ds = self._subset_domain(self.ds)
        self.times = self.ds["time"].values
        self.native_dt = self._validate_time_step()
        self.ocean_mask, self.static_fields = self._build_static_fields()
        self.loss_mask = self._build_loss_mask()
        min_length = spec.history + target_offset
        if len(self.times) < min_length:
            raise ValueError(f"Need at least {min_length} time steps, got {len(self.times)}.")
        self.valid_starts = self._compute_valid_starts()
        if len(self.valid_starts) == 0:
            raise ValueError(
                "No contiguous time windows found; data may be too sparse for "
                f"history={spec.history} + target_offset={target_offset}."
            )

    def _open_dataset(self, engine: str | None) -> Any:
        try:
            import xarray as xr
        except ImportError as exc:
            raise ImportError("Install real-data dependencies: pip install -e '.[real-data]'") from exc

        def _open_one(p: Path) -> Any:
            if p.suffix in {".zarr", ".zr"}:
                return xr.open_zarr(p)
            return xr.open_dataset(p, engine=engine)

        datasets = [_open_one(p) for p in self.paths]
        if len(datasets) == 1:
            return datasets[0]
        ds = xr.concat(datasets, dim="time")
        # Sort chronologically and drop any overlapping/duplicate timestamps.
        ds = ds.sortby("time")
        _, unique_idx = np.unique(ds["time"].values, return_index=True)
        if len(unique_idx) != ds.sizes["time"]:
            ds = ds.isel(time=np.sort(unique_idx))
        return ds

    def _validate_time_step(self) -> np.timedelta64:
        if len(self.times) < 2:
            raise ValueError("At least two timestamps are required to validate the time step.")
        diffs = np.diff(self.times)
        if np.any(diffs <= np.timedelta64(0)):
            raise ValueError("Dataset timestamps must be strictly increasing and unique.")
        native = diffs.min()
        expected = np.timedelta64(self.spec.dt_hours, "h")
        if native != expected:
            actual_hours = native / np.timedelta64(1, "h")
            raise ValueError(
                f"Dataset native time step is {actual_hours:g}h, but spec.dt_hours="
                f"{self.spec.dt_hours}. Use a matching model specification."
            )
        gaps = int(np.count_nonzero(diffs != expected))
        print(
            f"[dataset] validated {len(self.times)} timestamps at {self.spec.dt_hours}h; "
            f"{gaps} gap(s) will be excluded from training windows."
        )
        return native

    def _build_static_fields(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Derive land mask and a terrain-height proxy from available ERA5 fields."""
        if "sst" not in self.spec.surface_variables:
            ocean = np.ones(self.domain.shape, dtype=bool)
        else:
            sst = np.asarray(self.ds[self._name("sst")].isel(time=0).values, dtype=np.float32)
            ocean = np.isfinite(sst) & (sst > 200.0)

        if "sp" in self.spec.surface_variables:
            sample_count = min(12, len(self.times))
            sample_indices = np.linspace(0, len(self.times) - 1, sample_count, dtype=int)
            sp = np.asarray(
                self.ds[self._name("sp")].isel(time=sample_indices).mean("time").values,
                dtype=np.float32,
            )
            # Hypsometric approximation used only as a static terrain proxy.
            height = -8000.0 * np.log(np.clip(sp, 1000.0, None) / 101325.0)
            height = np.clip(height, -500.0, 6000.0) / 3000.0
        else:
            height = np.zeros(self.domain.shape, dtype=np.float32)
        static = torch.from_numpy(
            np.stack([(~ocean).astype(np.float32), height.astype(np.float32)], axis=0)
        )
        return torch.from_numpy(ocean), static

    def _build_loss_mask(self) -> torch.Tensor:
        mask = torch.ones((self.spec.prognostic_channels, self.domain.ny, self.domain.nx))
        if "sst" in self.spec.surface_variables:
            sst_idx = self.spec.upper_air_channels + self.spec.surface_variables.index("sst")
            mask[sst_idx] = self.ocean_mask
        return mask

    def _compute_valid_starts(self) -> np.ndarray:
        """Start indices whose full (history + target) window is gap-free.

        The native time step is inferred as the smallest positive gap between
        consecutive timestamps. A window starting at `i` is valid only if every
        consecutive step it touches equals that native step, so seams between
        non-contiguous years are skipped automatically.
        """
        needed = self.spec.history + self.target_offset - 1
        n = len(self.times)
        if n <= needed:
            return np.empty(0, dtype=np.int64)
        diffs = np.diff(self.times)
        positive = diffs[diffs > np.timedelta64(0)]
        native = positive.min() if positive.size else diffs.min()
        contiguous = diffs == native  # length n-1
        starts = []
        for i in range(n - needed):
            if contiguous[i : i + needed].all():
                starts.append(i)
        starts_arr = np.asarray(starts, dtype=np.int64)
        dropped = (n - needed) - len(starts_arr)
        if dropped > 0:
            print(
                f"[dataset] {len(starts_arr)} training windows "
                f"(native step {native / np.timedelta64(1, 'h'):g}h); "
                f"skipped {dropped} window(s) spanning time gaps."
            )
        return starts_arr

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
        return len(self.valid_starts)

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
            values = np.asarray(da.values, dtype=np.float32)
            if var == "sst":
                values = np.where(self.ocean_mask.numpy(), values, 273.15)
            arrays.append(values[None, ...])
        state = torch.from_numpy(np.concatenate(arrays, axis=0))
        if self.stats is not None:
            state = self.stats.normalize(state)
            if "sst" in self.spec.surface_variables:
                sst_idx = self.spec.upper_air_channels + self.spec.surface_variables.index("sst")
                state[sst_idx] = torch.where(self.ocean_mask, state[sst_idx], 0.0)
        return state

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = int(self.valid_starts[index])
        history = [self._read_state(start + offset) for offset in range(self.spec.history)]
        target = self._read_state(start + self.spec.history + self.target_offset - 1)
        boundary = target.clone()
        return {
            "history": torch.stack(history, dim=0),
            "target": target,
            "boundary": boundary,
            "loss_mask": self.loss_mask,
        }


def estimate_stats(dataset: AnalysisDataset, samples: int = 64) -> NormalizationStats:
    count = min(samples, len(dataset))
    if count <= 0:
        raise ValueError("Cannot estimate statistics from an empty dataset.")
    indices = np.linspace(0, len(dataset) - 1, count, dtype=int)
    total: torch.Tensor | None = None
    total_sq: torch.Tensor | None = None
    count_per_channel: torch.Tensor | None = None
    for idx in indices:
        state = dataset[idx]["target"]
        mask = dataset.loss_mask
        total = (state * mask).sum(dim=(1, 2)) if total is None else total + (state * mask).sum(dim=(1, 2))
        total_sq = (
            (state**2 * mask).sum(dim=(1, 2))
            if total_sq is None
            else total_sq + (state**2 * mask).sum(dim=(1, 2))
        )
        valid = mask.sum(dim=(1, 2))
        count_per_channel = valid if count_per_channel is None else count_per_channel + valid
    assert total is not None and total_sq is not None and count_per_channel is not None
    mean = total / count_per_channel.clamp_min(1.0)
    var = (total_sq / count_per_channel.clamp_min(1.0) - mean**2).clamp_min(1e-8)
    return NormalizationStats(mean=mean[:, None, None], std=torch.sqrt(var)[:, None, None])
