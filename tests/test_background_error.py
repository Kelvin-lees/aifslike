from pathlib import Path

import numpy as np
import torch

from kim_da.experiments.assimilate_graph_ose import load_background_error_settings
from kim_da.real_world.background_error import (
    DiagonalBackgroundErrorTransform,
    ForecastErrorBackgroundTransform,
    estimate_forecast_error_statistics,
)


def test_diagonal_transform_applies_channel_standard_deviation() -> None:
    transform = DiagonalBackgroundErrorTransform(torch.tensor([0.5, 2.0]))
    control = torch.ones(1, 2, 3, 4)

    increment = transform(control)

    assert torch.allclose(increment[:, 0], torch.full((1, 3, 4), 0.5))
    assert torch.allclose(increment[:, 1], torch.full((1, 3, 4), 2.0))


def test_forecast_error_transform_spreads_and_cross_correlates_impulse() -> None:
    transform = ForecastErrorBackgroundTransform(
        standard_deviation=torch.tensor([1.0, 2.0]),
        channel_correlation=torch.tensor([[1.0, 0.6], [0.6, 1.0]]),
        horizontal_sigma_grid=torch.tensor([1.0, 1.0]),
    )
    control = torch.zeros(1, 2, 9, 9, requires_grad=True)
    control.data[0, 0, 4, 4] = 1.0

    increment = transform(control)
    increment.square().sum().backward()

    assert increment[0, 0, 4, 3] != 0
    assert increment[0, 1, 4, 4] != 0
    assert control.grad is not None
    assert torch.isfinite(control.grad).all()


def test_forecast_error_statistics_are_finite_positive_and_loadable(tmp_path: Path) -> None:
    generator = torch.Generator().manual_seed(3)
    errors = []
    for _ in range(5):
        base = torch.randn(1, 12, 14, generator=generator)
        noise = torch.randn(1, 12, 14, generator=generator)
        errors.append(torch.cat([base, 0.7 * base + 0.3 * noise]))

    statistics = estimate_forecast_error_statistics(errors, spatial_stride=2)
    path = tmp_path / "background_error.npz"
    np.savez(path, **statistics)
    transform = ForecastErrorBackgroundTransform.from_npz(path)

    assert statistics["channel_correlation"].shape == (2, 2)
    assert np.all(statistics["standard_deviation"] > 0)
    assert np.all(np.isfinite(statistics["horizontal_sigma_grid"]))
    assert transform(torch.randn(1, 2, 12, 14)).shape == (1, 2, 12, 14)


def test_active_channel_subset_uses_its_empirical_correlation_block() -> None:
    transform = ForecastErrorBackgroundTransform(
        standard_deviation=torch.ones(3),
        channel_correlation=torch.tensor(
            [[1.0, 0.8, 0.4], [0.8, 1.0, 0.2], [0.4, 0.2, 1.0]]
        ),
        horizontal_sigma_grid=0.0,
        active_channels=[1, 2],
    )
    covariance = transform.channel_factor @ transform.channel_factor.T

    assert torch.allclose(covariance[1:, 1:], torch.tensor([[1.0, 0.2], [0.2, 1.0]]), atol=2e-5)
    assert torch.allclose(covariance[0, 1:], torch.zeros(2), atol=2e-5)


def test_namelist_background_error_settings_support_new_and_legacy_keys(tmp_path: Path) -> None:
    new_path = tmp_path / "new.yaml"
    new_path.write_text(
        "assimilation:\n"
        "  background_error:\n"
        "    type: forecast_error\n"
        "    forecast_error_stats: stats.npz\n",
        encoding="utf-8",
    )
    legacy_path = tmp_path / "legacy.yaml"
    legacy_path.write_text(
        "assimilation:\n  background_error_std: 0.6\n",
        encoding="utf-8",
    )

    assert load_background_error_settings(new_path)["type"] == "forecast_error"
    assert load_background_error_settings(legacy_path)["diagonal_std"] == 0.6
