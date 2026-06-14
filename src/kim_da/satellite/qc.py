from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .observations import RadianceObservationSet


@dataclass(frozen=True)
class RadianceQCConfig:
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    start_time: np.datetime64 | None = None
    end_time: np.datetime64 | None = None
    max_sensor_zenith_deg: float = 55.0
    min_brightness_temperature_k: float = 100.0
    max_brightness_temperature_k: float = 350.0
    reject_nonzero_provider_flags: bool = True


def apply_qc(
    observations: RadianceObservationSet,
    config: RadianceQCConfig,
) -> tuple[RadianceObservationSet, dict[str, int]]:
    finite_location = np.isfinite(observations.latitude) & np.isfinite(observations.longitude)
    finite_values = np.isfinite(observations.values).all(axis=1)
    domain = (
        (observations.latitude >= config.lat_min)
        & (observations.latitude <= config.lat_max)
        & (observations.longitude >= config.lon_min)
        & (observations.longitude <= config.lon_max)
    )
    angle = np.isfinite(observations.sensor_zenith) & (
        np.abs(observations.sensor_zenith) <= config.max_sensor_zenith_deg
    )
    time = np.ones(observations.nobs, dtype=bool)
    if config.start_time is not None:
        time &= observations.time >= config.start_time
    if config.end_time is not None:
        time &= observations.time < config.end_time
    provider = (
        observations.qc_flags == 0
        if config.reject_nonzero_provider_flags
        else np.ones(observations.nobs, dtype=bool)
    )
    value_range = np.ones(observations.nobs, dtype=bool)
    if observations.value_kind == "brightness_temperature":
        value_range = (
            (observations.values >= config.min_brightness_temperature_k)
            & (observations.values <= config.max_brightness_temperature_k)
        ).all(axis=1)
    accepted = finite_location & finite_values & domain & angle & time & provider & value_range
    counts = {
        "input": observations.nobs,
        "accepted": int(accepted.sum()),
        "rejected_nonfinite": int((~(finite_location & finite_values)).sum()),
        "rejected_domain": int((~domain).sum()),
        "rejected_angle": int((~angle).sum()),
        "rejected_time": int((~time).sum()),
        "rejected_provider_flag": int((~provider).sum()),
        "rejected_value_range": int((~value_range).sum()),
    }
    return observations.subset(accepted), counts


def thin_observations(
    observations: RadianceObservationSet,
    spatial_bin_deg: float = 0.5,
    time_bin_minutes: int = 60,
) -> RadianceObservationSet:
    """Keep the lowest-zenith footprint in each space/time bin."""
    if spatial_bin_deg <= 0 or time_bin_minutes <= 0:
        raise ValueError("Thinning bin sizes must be positive.")
    lat_bin = np.floor(observations.latitude / spatial_bin_deg).astype(np.int64)
    lon_bin = np.floor(observations.longitude / spatial_bin_deg).astype(np.int64)
    minutes = observations.time.astype("datetime64[m]").astype(np.int64)
    time_bin = minutes // time_bin_minutes
    keys = np.stack([time_bin, lat_bin, lon_bin], axis=1)
    order = np.argsort(np.abs(observations.sensor_zenith), kind="stable")
    keep: list[int] = []
    seen: set[tuple[int, int, int]] = set()
    for index in order:
        key = tuple(int(value) for value in keys[index])
        if key not in seen:
            seen.add(key)
            keep.append(int(index))
    mask = np.zeros(observations.nobs, dtype=bool)
    mask[keep] = True
    return observations.subset(mask)
