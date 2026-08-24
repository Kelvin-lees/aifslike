from __future__ import annotations

import pytest
import torch

from kim_da.experiments.assimilate_graph_ose import (
    observation_departure_diagnostics,
    trajectory_metrics,
    variable_channel_groups,
)
from kim_da.real_world.assimilation import RealRadianceBatch
from kim_da.real_world.config import EastAsiaDomain, RealAtmosphereSpec
from kim_da.real_world.radiance import PressureLevelRadianceOperator, RealSatelliteChannelSet


def test_trajectory_metrics_report_each_physical_variable() -> None:
    spec = RealAtmosphereSpec(
        pressure_levels_hpa=(1000, 500),
        upper_air_variables=("t", "q"),
        surface_variables=("t2m",),
    )
    truth = torch.zeros(1, 2, 5, 2, 2)
    background = torch.ones_like(truth)
    analysis = background.clone()
    analysis[:, :, 0:2] = 0.5
    analysis[:, :, 2:4] = 0.75
    loss_mask = torch.ones(1, 5, 2, 2)
    channel_scale = torch.tensor([2.0, 2.0, 10.0, 10.0, 5.0]).reshape(5, 1, 1)

    groups = variable_channel_groups(spec)
    rows = trajectory_metrics(
        background,
        analysis,
        truth,
        loss_mask,
        groups["t"],
        groups,
        channel_scale,
    )

    assert groups == {"t": [0, 1], "q": [2, 3], "t2m": [4]}
    assert len(rows) == 2
    assert set(rows[0]["variables"]) == {"t", "q", "t2m"}
    assert rows[0]["variables"]["t"]["impact_percent"] == pytest.approx(50.0)
    assert rows[0]["variables"]["t"]["background_rmse_physical"] == pytest.approx(2.0)
    assert rows[0]["variables"]["t"]["analysis_bias_physical"] == pytest.approx(1.0)
    assert rows[0]["variables"]["q"]["impact_percent"] == pytest.approx(25.0)
    assert rows[0]["variables"]["t2m"]["impact_percent"] == pytest.approx(0.0)


def test_withheld_departures_compare_background_and_analysis() -> None:
    domain = EastAsiaDomain(
        lat_min=0,
        lat_max=2,
        lon_min=0,
        lon_max=2,
        dlat=1,
        dlon=1,
    )
    spec = RealAtmosphereSpec(
        pressure_levels_hpa=(1000,),
        upper_air_variables=("t",),
        surface_variables=(),
    )
    channel_set = RealSatelliteChannelSet(
        name="test",
        channels=("1",),
        variable="t",
        peak_levels_hpa=(1000,),
        widths_hpa=(100,),
        error_std=(1.0,),
    )
    operator = PressureLevelRadianceOperator(domain, spec)
    background = torch.zeros(1, 2, 1, 3, 3)
    analysis = torch.ones_like(background)
    latlon = torch.tensor([[1.0, 1.0]])
    observations = [
        RealRadianceBatch(
            time_index=time_index,
            channel_set=channel_set,
            latlon=latlon,
            values=torch.ones(1, 1, 1),
            error_std=torch.ones(1),
        )
        for time_index in range(2)
    ]

    diagnostics = observation_departure_diagnostics(
        background,
        analysis,
        observations,
        operator,
    )

    assert diagnostics is not None
    assert diagnostics["scalar_observations"] == 2
    aggregate = diagnostics["aggregate"]
    assert aggregate["o_minus_b_normalized_rms"] == pytest.approx(1.0)
    assert aggregate["o_minus_a_normalized_rms"] == pytest.approx(0.0)
    assert aggregate["normalized_rms_improvement_percent"] == pytest.approx(100.0)
    assert set(diagnostics["by_channel"]) == {"1"}
