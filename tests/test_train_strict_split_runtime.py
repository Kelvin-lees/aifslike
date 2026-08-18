from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kim_da.experiments.train_strict_split import (
    RuntimeController,
    epoch_sample_order,
    progress_state,
    resolve_resume_path,
    save_checkpoint,
    validate_runtime_args,
)
from kim_da.real_world.dataset import NormalizationStats


def runtime_args(tmp_path: Path, **overrides: object) -> Namespace:
    values = {
        "resume": None,
        "resume_if_exists": False,
        "output_dir": tmp_path,
        "max_runtime_minutes": 300.0,
        "checkpoint_every_steps": 100,
        "evaluation_reserve_minutes": 60.0,
        "seed": 7,
        "batch_size": 1,
    }
    values.update(overrides)
    return Namespace(**values)


def test_runtime_controller_honors_deadline_and_signal() -> None:
    now = [100.0]
    controller = RuntimeController(5.0, clock=lambda: now[0])

    assert controller.remaining_seconds == pytest.approx(300.0)
    assert not controller.stop_requested
    now[0] = 400.0
    assert controller.stop_requested
    assert controller.stop_reason == "maximum runtime reached"

    signal_controller = RuntimeController(0.0, clock=lambda: now[0])
    signal_controller.request_stop(15, None)
    assert signal_controller.stop_requested
    assert signal_controller.stop_reason == "received SIGTERM"


def test_epoch_order_can_resume_from_an_exact_sample_position() -> None:
    indices = list(range(20))
    order = epoch_sample_order(indices, seed=11, epoch=3)

    assert order == epoch_sample_order(indices, seed=11, epoch=3)
    assert order != epoch_sample_order(indices, seed=11, epoch=4)
    assert sorted(order) == indices
    assert order[7:] == epoch_sample_order(indices, seed=11, epoch=3)[7:]


def test_resume_if_exists_and_runtime_argument_validation(tmp_path: Path) -> None:
    args = runtime_args(tmp_path, resume_if_exists=True)
    assert resolve_resume_path(args) is None

    checkpoint = tmp_path / "last_checkpoint.pt"
    checkpoint.touch()
    assert resolve_resume_path(args) == checkpoint

    with pytest.raises(ValueError, match="either --resume"):
        validate_runtime_args(runtime_args(tmp_path, resume=checkpoint, resume_if_exists=True))
    with pytest.raises(ValueError, match="non-negative"):
        validate_runtime_args(runtime_args(tmp_path, max_runtime_minutes=-1.0))


def test_checkpoint_is_atomic_and_contains_mid_epoch_progress(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    stats = NormalizationStats(
        mean=torch.zeros(2, 1, 1),
        std=torch.ones(2, 1, 1),
    )
    dataset = SimpleNamespace(
        domain="test-domain",
        spec=SimpleNamespace(dt_hours=1),
        paths=[Path("train.zarr")],
    )
    args = runtime_args(tmp_path, batch_size=2)
    training_state = progress_state(
        current_epoch=2,
        samples_completed_in_epoch=14,
        train_total=1.25,
        train_count=7,
        global_step=19,
        train_indices=list(range(30)),
        args=args,
    )
    path = tmp_path / "last_checkpoint.pt"

    save_checkpoint(
        path,
        model,
        dataset,
        stats,
        {"architecture": "test"},
        epoch=1,
        validation_loss=0.5,
        optimizer=optimizer,
        training_state=training_state,
    )
    saved = torch.load(path, map_location="cpu", weights_only=False)

    assert path.is_file()
    assert not path.with_suffix(".pt.tmp").exists()
    assert saved["training_state"] == training_state
    assert saved["training_state"]["samples_completed_in_epoch"] == 14
    assert saved["training_state"]["global_step"] == 19
    assert "optimizer" in saved
    assert "rng_state" in saved
    np.testing.assert_array_equal(saved["stats_mean"], stats.mean)
