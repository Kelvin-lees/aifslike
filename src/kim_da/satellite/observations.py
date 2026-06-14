from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class RadianceObservationSet:
    """Provider-independent L1B radiance/brightness-temperature swath."""

    instrument: str
    satellite: str
    value_kind: str
    channels: np.ndarray
    values: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray
    time: np.ndarray
    sensor_zenith: np.ndarray
    sensor_azimuth: np.ndarray
    solar_zenith: np.ndarray
    solar_azimuth: np.ndarray
    scan_position: np.ndarray
    surface_type: np.ndarray
    qc_flags: np.ndarray
    error_std: np.ndarray

    def __post_init__(self) -> None:
        nobs = len(self.latitude)
        nchan = len(self.channels)
        expected_vectors = {
            "longitude": self.longitude,
            "time": self.time,
            "sensor_zenith": self.sensor_zenith,
            "sensor_azimuth": self.sensor_azimuth,
            "solar_zenith": self.solar_zenith,
            "solar_azimuth": self.solar_azimuth,
            "scan_position": self.scan_position,
            "surface_type": self.surface_type,
            "qc_flags": self.qc_flags,
        }
        if self.values.shape != (nobs, nchan):
            raise ValueError(f"values must have shape {(nobs, nchan)}, got {self.values.shape}.")
        for name, value in expected_vectors.items():
            if value.shape != (nobs,):
                raise ValueError(f"{name} must have shape {(nobs,)}, got {value.shape}.")
        if self.error_std.shape != (nchan,):
            raise ValueError(f"error_std must have shape {(nchan,)}, got {self.error_std.shape}.")
        if self.value_kind not in {"brightness_temperature", "radiance"}:
            raise ValueError("value_kind must be 'brightness_temperature' or 'radiance'.")
        if not np.issubdtype(self.time.dtype, np.datetime64):
            raise ValueError("time must use numpy datetime64.")

    @property
    def nobs(self) -> int:
        return self.values.shape[0]

    @property
    def nchannels(self) -> int:
        return self.values.shape[1]

    def subset(self, mask: np.ndarray) -> "RadianceObservationSet":
        if mask.dtype != bool or mask.shape != (self.nobs,):
            raise ValueError(f"mask must be boolean with shape {(self.nobs,)}.")
        return RadianceObservationSet(
            instrument=self.instrument,
            satellite=self.satellite,
            value_kind=self.value_kind,
            channels=self.channels.copy(),
            values=self.values[mask],
            latitude=self.latitude[mask],
            longitude=self.longitude[mask],
            time=self.time[mask],
            sensor_zenith=self.sensor_zenith[mask],
            sensor_azimuth=self.sensor_azimuth[mask],
            solar_zenith=self.solar_zenith[mask],
            solar_azimuth=self.solar_azimuth[mask],
            scan_position=self.scan_position[mask],
            surface_type=self.surface_type[mask],
            qc_flags=self.qc_flags[mask],
            error_std=self.error_std.copy(),
        )

    def select_channels(self, channels: list[int]) -> "RadianceObservationSet":
        indices = [int(np.where(self.channels == channel)[0][0]) for channel in channels]
        return RadianceObservationSet(
            instrument=self.instrument,
            satellite=self.satellite,
            value_kind=self.value_kind,
            channels=self.channels[indices],
            values=self.values[:, indices],
            latitude=self.latitude.copy(),
            longitude=self.longitude.copy(),
            time=self.time.copy(),
            sensor_zenith=self.sensor_zenith.copy(),
            sensor_azimuth=self.sensor_azimuth.copy(),
            solar_zenith=self.solar_zenith.copy(),
            solar_azimuth=self.solar_azimuth.copy(),
            scan_position=self.scan_position.copy(),
            surface_type=self.surface_type.copy(),
            qc_flags=self.qc_flags.copy(),
            error_std=self.error_std[indices],
        )

    def save_npz(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            instrument=np.array(self.instrument),
            satellite=np.array(self.satellite),
            value_kind=np.array(self.value_kind),
            channels=self.channels,
            values=self.values,
            latitude=self.latitude,
            longitude=self.longitude,
            time=self.time.astype("datetime64[ns]").astype(np.int64),
            sensor_zenith=self.sensor_zenith,
            sensor_azimuth=self.sensor_azimuth,
            solar_zenith=self.solar_zenith,
            solar_azimuth=self.solar_azimuth,
            scan_position=self.scan_position,
            surface_type=self.surface_type,
            qc_flags=self.qc_flags,
            error_std=self.error_std,
        )

    @classmethod
    def from_npz(cls, path: str | Path) -> "RadianceObservationSet":
        data = np.load(path)
        return cls(
            instrument=str(data["instrument"]),
            satellite=str(data["satellite"]),
            value_kind=str(data["value_kind"]),
            channels=data["channels"],
            values=data["values"],
            latitude=data["latitude"],
            longitude=data["longitude"],
            time=data["time"].astype("datetime64[ns]"),
            sensor_zenith=data["sensor_zenith"],
            sensor_azimuth=data["sensor_azimuth"],
            solar_zenith=data["solar_zenith"],
            solar_azimuth=data["solar_azimuth"],
            scan_position=data["scan_position"],
            surface_type=data["surface_type"],
            qc_flags=data["qc_flags"],
            error_std=data["error_std"],
        )
