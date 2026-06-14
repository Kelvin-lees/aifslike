from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .observations import RadianceObservationSet


@dataclass(frozen=True)
class L1BVariableMap:
    """Variable mapping for provider-converted ATOVS/MHS L1B NetCDF files."""

    values: str = "brightness_temperature"
    latitude: str = "latitude"
    longitude: str = "longitude"
    time: str = "time"
    channel: str = "channel"
    sensor_zenith: str = "sensor_zenith_angle"
    sensor_azimuth: str | None = "sensor_azimuth_angle"
    solar_zenith: str | None = "solar_zenith_angle"
    solar_azimuth: str | None = "solar_azimuth_angle"
    scan_position: str | None = "scan_position"
    surface_type: str | None = "surface_type"
    qc_flags: str | None = "quality_flag"


def _broadcast_flat(da: Any, footprint_dims: tuple[str, ...], ds: Any) -> np.ndarray:
    broadcasted = da.broadcast_like(ds[list(footprint_dims)[0]])
    for dim in footprint_dims[1:]:
        broadcasted = broadcasted.broadcast_like(ds[dim])
    return np.asarray(broadcasted.transpose(*footprint_dims).values).reshape(-1)


def _flat_optional(
    ds: Any,
    name: str | None,
    footprint_dims: tuple[str, ...],
    default: float | int,
    dtype: np.dtype,
) -> np.ndarray:
    if name is None or name not in ds:
        return np.full(int(np.prod([ds.sizes[dim] for dim in footprint_dims])), default, dtype=dtype)
    return _broadcast_flat(ds[name], footprint_dims, ds).astype(dtype)


def read_l1b_netcdf(
    path: str | Path,
    instrument: str,
    satellite: str,
    variable_map: L1BVariableMap | None = None,
    value_kind: str = "brightness_temperature",
    error_std: np.ndarray | None = None,
    engine: str | None = None,
) -> RadianceObservationSet:
    """Read a provider-converted L1B NetCDF into the common swath schema.

    Raw NOAA CLASS binary and EUMETSAT EPS formats should first be decoded to
    NetCDF/BUFR with provider tools. The mapping keeps the downstream pipeline
    independent of those provider-specific names.
    """
    try:
        import xarray as xr
    except ImportError as exc:
        raise ImportError("Install real-data dependencies to read L1B NetCDF files.") from exc
    mapping = variable_map or L1BVariableMap()
    ds = xr.open_dataset(path, engine=engine)
    values = ds[mapping.values]
    if mapping.channel not in values.dims:
        raise ValueError(f"{mapping.values} must contain channel dimension {mapping.channel!r}.")
    footprint_dims = tuple(dim for dim in values.dims if dim != mapping.channel)
    values_flat = np.asarray(values.transpose(*footprint_dims, mapping.channel).values, dtype=np.float32)
    values_flat = values_flat.reshape(-1, values.sizes[mapping.channel])
    channels = np.asarray(ds[mapping.channel].values, dtype=np.int32)
    if error_std is None:
        error_std = np.ones(len(channels), dtype=np.float32)
    return RadianceObservationSet(
        instrument=instrument.lower(),
        satellite=satellite.lower(),
        value_kind=value_kind,
        channels=channels,
        values=values_flat,
        latitude=_broadcast_flat(ds[mapping.latitude], footprint_dims, ds).astype(np.float32),
        longitude=_broadcast_flat(ds[mapping.longitude], footprint_dims, ds).astype(np.float32),
        time=_broadcast_flat(ds[mapping.time], footprint_dims, ds).astype("datetime64[ns]"),
        sensor_zenith=_broadcast_flat(ds[mapping.sensor_zenith], footprint_dims, ds).astype(np.float32),
        sensor_azimuth=_flat_optional(ds, mapping.sensor_azimuth, footprint_dims, 0.0, np.dtype("float32")),
        solar_zenith=_flat_optional(ds, mapping.solar_zenith, footprint_dims, 0.0, np.dtype("float32")),
        solar_azimuth=_flat_optional(ds, mapping.solar_azimuth, footprint_dims, 0.0, np.dtype("float32")),
        scan_position=_flat_optional(ds, mapping.scan_position, footprint_dims, -1, np.dtype("int16")),
        surface_type=_flat_optional(ds, mapping.surface_type, footprint_dims, -1, np.dtype("int16")),
        qc_flags=_flat_optional(ds, mapping.qc_flags, footprint_dims, 0, np.dtype("int32")),
        error_std=np.asarray(error_std, dtype=np.float32),
    )
