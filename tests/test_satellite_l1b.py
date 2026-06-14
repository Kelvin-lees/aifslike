from pathlib import Path

import numpy as np
import torch
import xarray as xr

from kim_da.real_world.config import EastAsiaDomain, RealAtmosphereSpec
from kim_da.satellite import (
    DifferentiableRTTOV,
    MockRTTOVBackend,
    RTTOV14Backend,
    RadianceObservationSet,
    RadianceQCConfig,
    apply_qc,
    read_l1b_netcdf,
    state_to_rttov_profiles,
    thin_observations,
)


def synthetic_observations() -> RadianceObservationSet:
    return RadianceObservationSet(
        instrument="mhs",
        satellite="metop-b",
        value_kind="brightness_temperature",
        channels=np.array([3, 4]),
        values=np.array([[250, 251], [252, 253], [500, 254]], dtype=np.float32),
        latitude=np.array([35.0, 35.1, 35.2], dtype=np.float32),
        longitude=np.array([127.0, 127.1, 127.2], dtype=np.float32),
        time=np.array(["2025-01-01T00:00", "2025-01-01T00:10", "2025-01-01T00:20"], dtype="datetime64[ns]"),
        sensor_zenith=np.array([20.0, 10.0, 5.0], dtype=np.float32),
        sensor_azimuth=np.zeros(3, dtype=np.float32),
        solar_zenith=np.zeros(3, dtype=np.float32),
        solar_azimuth=np.zeros(3, dtype=np.float32),
        scan_position=np.array([1, 2, 3], dtype=np.int16),
        surface_type=np.zeros(3, dtype=np.int16),
        qc_flags=np.zeros(3, dtype=np.int32),
        error_std=np.array([1.0, 1.2], dtype=np.float32),
    )


def test_qc_and_thinning() -> None:
    observations = synthetic_observations()
    accepted, counts = apply_qc(
        observations,
        RadianceQCConfig(lat_min=30, lat_max=40, lon_min=120, lon_max=135),
    )
    thinned = thin_observations(accepted, spatial_bin_deg=1.0, time_bin_minutes=60)

    assert counts["accepted"] == 2
    assert thinned.nobs == 1
    assert thinned.sensor_zenith[0] == 10.0


def test_npz_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "obs.npz"
    observations = synthetic_observations()
    observations.save_npz(path)
    loaded = RadianceObservationSet.from_npz(path)

    assert loaded.instrument == "mhs"
    assert np.array_equal(loaded.values, observations.values)
    assert np.array_equal(loaded.time, observations.time)


def test_read_provider_converted_l1b_netcdf(tmp_path: Path) -> None:
    path = tmp_path / "mhs_l1b.nc"
    ds = xr.Dataset(
        {
            "brightness_temperature": (
                ("scanline", "pixel", "channel"),
                np.full((2, 3, 2), 250.0, dtype=np.float32),
            ),
            "latitude": (("scanline", "pixel"), np.full((2, 3), 35.0)),
            "longitude": (("scanline", "pixel"), np.full((2, 3), 127.0)),
            "sensor_zenith_angle": (("scanline", "pixel"), np.full((2, 3), 20.0)),
            "time": (
                ("scanline",),
                np.array(["2025-01-01T00:00", "2025-01-01T00:10"], dtype="datetime64[ns]"),
            ),
        },
        coords={"scanline": [0, 1], "pixel": [0, 1, 2], "channel": [3, 4]},
    )
    ds.to_netcdf(path, engine="scipy")

    observations = read_l1b_netcdf(path, instrument="mhs", satellite="metop-b", engine="scipy")

    assert observations.values.shape == (6, 2)
    assert observations.time.shape == (6,)
    assert np.array_equal(observations.channels, [3, 4])


def test_mock_rttov_gradient_reaches_model_state() -> None:
    domain = EastAsiaDomain(lat_min=0, lat_max=2, lon_min=0, lon_max=2, dlat=1, dlon=1)
    spec = RealAtmosphereSpec(
        pressure_levels_hpa=(1000, 500),
        upper_air_variables=("t", "q"),
        surface_variables=("sp", "t2m", "sst"),
        history=2,
        dt_hours=1,
    )
    state = torch.ones(1, spec.prognostic_channels, 3, 3, requires_grad=True)
    profiles = state_to_rttov_profiles(
        state,
        latlon=torch.tensor([[1.0, 1.0]]),
        sensor_zenith_deg=torch.tensor([20.0]),
        sensor_azimuth_deg=torch.tensor([90.0]),
        domain=domain,
        spec=spec,
    )
    operator = DifferentiableRTTOV(MockRTTOVBackend(), channels=[3, 4])

    output = operator(profiles)
    output.sum().backward()

    assert output.shape == (1, 2, 1)
    assert state.grad is not None
    assert torch.isfinite(state.grad).all()
    assert state.grad.abs().sum() > 0


def test_unconfigured_rttov14_backend_fails_clearly() -> None:
    backend = RTTOV14Backend()
    array = np.ones((1, 1), dtype=np.float32)

    try:
        backend.simulate(array, array, array, array, array, np.array([1], dtype=np.int32))
    except RuntimeError as exc:
        assert "RTTOV14 backend is not configured" in str(exc)
    else:
        raise AssertionError("An unconfigured RTTOV14 backend must not run.")
