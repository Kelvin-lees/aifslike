from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from kim_da.real_world.config import EastAsiaDomain, RealAtmosphereSpec
from kim_da.real_world.dataset import AnalysisDataset, estimate_stats


def write_dataset(path: Path, dt_hours: int) -> None:
    times = (
        np.datetime64("2025-01-01T00", "ns")
        + np.arange(4) * np.timedelta64(dt_hours, "h")
    )
    levels = [1000, 500]
    lat = [0.0, 1.0]
    lon = [0.0, 1.0, 2.0]
    upper_shape = (len(times), len(levels), len(lat), len(lon))
    surface_shape = (len(times), len(lat), len(lon))
    sst = np.full(surface_shape, 290.0, dtype=np.float32)
    sst[:, 0, 0] = 0.0
    ds = xr.Dataset(
        {
            "t": (("time", "level", "latitude", "longitude"), np.full(upper_shape, 270.0)),
            "sst": (("time", "latitude", "longitude"), sst),
            "sp": (("time", "latitude", "longitude"), np.full(surface_shape, 100000.0)),
        },
        coords={"time": times, "level": levels, "latitude": lat, "longitude": lon},
    )
    ds.to_netcdf(path, engine="scipy")


def dataset_spec() -> tuple[EastAsiaDomain, RealAtmosphereSpec]:
    return (
        EastAsiaDomain(lat_min=0, lat_max=1, lon_min=0, lon_max=2, dlat=1, dlon=1),
        RealAtmosphereSpec(
            pressure_levels_hpa=(1000, 500),
            upper_air_variables=("t",),
            surface_variables=("sst", "sp"),
            history=2,
            dt_hours=1,
        ),
    )


def test_dataset_rejects_wrong_native_time_step(tmp_path: Path) -> None:
    path = tmp_path / "analysis.nc"
    write_dataset(path, dt_hours=3)
    domain, spec = dataset_spec()

    with pytest.raises(ValueError, match="native time step"):
        AnalysisDataset(path, domain, spec, engine="scipy", interpolate_to_domain=False)


def test_sst_land_is_masked_from_stats_and_loss(tmp_path: Path) -> None:
    path = tmp_path / "analysis.nc"
    write_dataset(path, dt_hours=1)
    domain, spec = dataset_spec()
    dataset = AnalysisDataset(path, domain, spec, engine="scipy", interpolate_to_domain=False)
    stats = estimate_stats(dataset, samples=2)
    dataset.stats = stats
    sample = dataset[0]
    sst_idx = spec.upper_air_channels

    assert sample["loss_mask"][sst_idx, 0, 0] == 0
    assert sample["target"][sst_idx, 0, 0] == 0
    assert dataset.static_fields[0, 0, 0] == 1
    assert abs(float(stats.mean[sst_idx]) - 290.0) < 1e-4
