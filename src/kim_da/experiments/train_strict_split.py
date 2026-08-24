"""Train, validate, and test Regional AIFS with a strict chronological split.

Dependencies:
  Runtime:
    - Python 3.9+
  Python packages:
    - torch, numpy, matplotlib, xarray, and a NetCDF/Zarr backend
  External commands:
    - none
  Suggested environment modules:
    - none; use the project virtual environment or editable installation
  Preflight checks:
    - python3 -c "import torch,numpy,matplotlib,xarray"
  Example:
    - python3 -m kim_da.experiments.train_strict_split --help
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import random
import signal
import time
from types import FrameType
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from kim_da.real_world import (
    AnalysisDataset,
    NormalizationStats,
    PersistenceBoundaryProvider,
    SequenceBoundaryProvider,
    build_real_aifs,
    east_asia_025_spec,
)
from kim_da.real_world.dataset import estimate_stats


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--train-data", nargs="+", required=True)
    p.add_argument("--eval-data", required=True)
    p.add_argument("--validation-end", default="2025-07-01T00:00")
    p.add_argument("--test-end", default="2026-01-01T00:00")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument(
        "--architecture",
        choices=("explicit_graph_gnn", "legacy_grid_mesh_gnn"),
        default="explicit_graph_gnn",
    )
    p.add_argument("--processor-blocks", type=int, default=4)
    p.add_argument("--mesh-stride", type=int, default=8)
    p.add_argument("--mesh-levels", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--stats", default=None)
    p.add_argument("--save-stats", default="strict_split_stats.npz")
    p.add_argument("--stats-samples", type=int, default=256)
    p.add_argument("--train-samples", type=int, default=0,
                   help="Evenly sampled training windows; 0 uses every window.")
    p.add_argument("--validation-samples", type=int, default=256)
    p.add_argument("--test-samples", type=int, default=512)
    p.add_argument("--rollout-steps", type=int, nargs="+", default=[1, 6, 12, 24],
                   help="Lead steps used for rollout evaluation on validation/test subsets.")
    p.add_argument("--rollout-samples", type=int, default=64,
                   help="Maximum validation/test windows used for rollout metrics.")
    p.add_argument("--rollout-every", type=int, default=1,
                   help="Evaluate rollout metrics every N epochs (0 disables epoch rollout metrics).")
    p.add_argument(
        "--rollout-boundary-source",
        choices=("persistence", "oracle"),
        default="persistence",
        help="Boundary source for rollout metrics; oracle results must be labelled separately.",
    )
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--output-dir", type=Path, default=Path("strict_split_run"))
    p.add_argument("--resume", type=Path, default=None,
                   help="Resume training state from a checkpoint written by this script.")
    p.add_argument(
        "--resume-if-exists",
        action="store_true",
        help="Resume output-dir/last_checkpoint.pt when it exists; otherwise start a new run.",
    )
    p.add_argument(
        "--max-runtime-minutes",
        type=float,
        default=0.0,
        help="Stop safely after this many minutes; 0 disables the runtime limit.",
    )
    p.add_argument(
        "--checkpoint-every-steps",
        type=int,
        default=100,
        help="Save last_checkpoint.pt every N optimizer steps; 0 disables periodic saves.",
    )
    p.add_argument(
        "--evaluation-reserve-minutes",
        type=float,
        default=60.0,
        help="Defer validation/test to the next run when less time remains after training.",
    )
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


class RuntimeController:
    """Track a wall-clock deadline and graceful termination signals."""

    def __init__(
        self,
        max_runtime_minutes: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self.started_at = clock()
        self.deadline = (
            None
            if max_runtime_minutes <= 0
            else self.started_at + max_runtime_minutes * 60.0
        )
        self.signal_name: str | None = None

    def request_stop(self, signum: int, frame: FrameType | None) -> None:
        del frame
        try:
            self.signal_name = signal.Signals(signum).name
        except ValueError:
            self.signal_name = str(signum)

    @property
    def stop_requested(self) -> bool:
        return self.signal_name is not None or (
            self.deadline is not None and self._clock() >= self.deadline
        )

    @property
    def remaining_seconds(self) -> float | None:
        if self.deadline is None:
            return None
        return max(0.0, self.deadline - self._clock())

    @property
    def stop_reason(self) -> str:
        if self.signal_name is not None:
            return f"received {self.signal_name}"
        return "maximum runtime reached"


class EvaluationInterrupted(RuntimeError):
    """Stop an evaluation phase so it can be restarted from its checkpoint."""


def validate_runtime_args(args: argparse.Namespace) -> None:
    if args.resume is not None and args.resume_if_exists:
        raise ValueError("Pass either --resume or --resume-if-exists, not both.")
    if args.max_runtime_minutes < 0:
        raise ValueError("--max-runtime-minutes must be non-negative.")
    if args.checkpoint_every_steps < 0:
        raise ValueError("--checkpoint-every-steps must be non-negative.")
    if args.evaluation_reserve_minutes < 0:
        raise ValueError("--evaluation-reserve-minutes must be non-negative.")


def resolve_resume_path(args: argparse.Namespace) -> Path | None:
    if args.resume is not None:
        if not args.resume.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        return args.resume
    candidate = args.output_dir / "last_checkpoint.pt"
    return candidate if args.resume_if_exists and candidate.is_file() else None


def epoch_sample_order(indices: list[int], seed: int, epoch: int) -> list[int]:
    """Return a reproducible per-epoch permutation for exact mid-epoch resume."""

    generator = torch.Generator().manual_seed(seed + epoch)
    permutation = torch.randperm(len(indices), generator=generator).tolist()
    return [indices[position] for position in permutation]


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.backends.mps.is_available() and hasattr(torch.mps, "get_rng_state"):
        state["mps"] = torch.mps.get_rng_state()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "mps" in state and torch.backends.mps.is_available() and hasattr(torch.mps, "set_rng_state"):
        torch.mps.set_rng_state(state["mps"])


def split_indices(dataset: AnalysisDataset, start: str, end: str) -> list[int]:
    start_time = np.datetime64(start)
    end_time = np.datetime64(end)
    target_indices = dataset.valid_starts + dataset.spec.history + dataset.target_offset - 1
    target_times = dataset.times[target_indices]
    return np.flatnonzero((target_times >= start_time) & (target_times < end_time)).tolist()


def evenly_sample(indices: list[int], count: int) -> list[int]:
    if count <= 0 or count >= len(indices):
        return indices
    positions = np.linspace(0, len(indices) - 1, count, dtype=int)
    return [indices[position] for position in positions]


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (((prediction - target) ** 2) * mask).sum() / mask.sum().clamp_min(1.0)


def contiguous_for_lead(dataset: AnalysisDataset, sample_index: int, lead_steps: int) -> bool:
    start = int(dataset.valid_starts[sample_index])
    target_index = start + dataset.spec.history - 1 + lead_steps
    if target_index >= len(dataset.times):
        return False
    diffs = np.diff(dataset.times[start : target_index + 1])
    return bool((diffs == dataset.native_dt).all())


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    should_stop: Callable[[], bool] | None = None,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    for batch in loader:
        prediction = model(batch["history"].to(device), boundary=batch["boundary"].to(device))
        loss = masked_mse(prediction, batch["target"].to(device), batch["loss_mask"].to(device))
        total += float(loss.cpu())
        count += 1
        if should_stop is not None and should_stop():
            raise EvaluationInterrupted
    return total / max(count, 1)


@torch.no_grad()
def evaluate_rollout(
    model: torch.nn.Module,
    dataset: AnalysisDataset,
    indices: list[int],
    device: torch.device,
    rollout_steps: list[int],
    max_samples: int,
    boundary_source: str,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, float]:
    if not rollout_steps:
        return {}
    leads = sorted(set(step for step in rollout_steps if step > 0))
    if not leads:
        return {}
    usable = [idx for idx in indices if contiguous_for_lead(dataset, idx, max(leads))]
    usable = evenly_sample(usable, max_samples)
    if not usable:
        return {f"rollout_mse_t{lead}": float("nan") for lead in leads}

    model.eval()
    totals = {lead: 0.0 for lead in leads}
    count = 0
    loss_mask = dataset.loss_mask.to(device)
    for sample_index in usable:
        start = int(dataset.valid_starts[sample_index])
        history = torch.stack(
            [dataset._read_state(start + offset) for offset in range(dataset.spec.history)],
            dim=0,
        ).unsqueeze(0).to(device)
        if boundary_source == "oracle":
            boundary_states = [
                dataset._read_state(start + dataset.spec.history - 1 + lead)
                for lead in range(1, max(leads) + 1)
            ]
            provider = SequenceBoundaryProvider(
                torch.stack(boundary_states, dim=0).unsqueeze(0).to(device),
                source="evaluation-oracle",
            )
        else:
            provider = PersistenceBoundaryProvider()
        forecast = model.differentiable_rollout(
            history, max(leads), boundary_provider=provider
        )
        for lead in leads:
            target = dataset._read_state(start + dataset.spec.history - 1 + lead).unsqueeze(0).to(device)
            loss = masked_mse(forecast[:, lead - 1], target, loss_mask)
            totals[lead] += float(loss.cpu())
        count += 1
        if should_stop is not None and should_stop():
            raise EvaluationInterrupted
    return {f"rollout_mse_t{lead}": totals[lead] / max(count, 1) for lead in leads}


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    dataset: AnalysisDataset,
    stats: NormalizationStats,
    model_config: dict[str, int | str],
    epoch: int,
    validation_loss: float,
    optimizer: torch.optim.Optimizer | None = None,
    history: list[dict[str, float]] | None = None,
    best_loss: float | None = None,
    bad_epochs: int = 0,
    training_state: dict[str, Any] | None = None,
) -> None:
    checkpoint = {
        "model": model.state_dict(),
        "domain": dataset.domain,
        "spec": dataset.spec,
        "stats_mean": stats.mean,
        "stats_std": stats.std,
        "model_config": model_config,
        "data_paths": [str(path) for path in dataset.paths],
        "dt_hours": dataset.spec.dt_hours,
        "epoch": epoch,
        "validation_loss": validation_loss,
        "best_loss": validation_loss if best_loss is None else best_loss,
        "bad_epochs": bad_epochs,
        "history": [] if history is None else history,
        "rng_state": capture_rng_state(),
    }
    if training_state is not None:
        checkpoint["training_state"] = training_state
    if optimizer is not None:
        checkpoint["optimizer"] = optimizer.state_dict()
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


def progress_state(
    *,
    current_epoch: int,
    samples_completed_in_epoch: int,
    train_total: float,
    train_count: int,
    global_step: int,
    train_indices: list[int],
    args: argparse.Namespace,
    final_evaluation_complete: bool = False,
) -> dict[str, Any]:
    return {
        "current_epoch": current_epoch,
        "samples_completed_in_epoch": samples_completed_in_epoch,
        "train_total": train_total,
        "train_count": train_count,
        "global_step": global_step,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "train_indices": train_indices,
        "final_evaluation_complete": final_evaluation_complete,
    }


def write_history(output_dir: Path, history: list[dict[str, float]]) -> None:
    preferred = ["epoch", "train_loss", "validation_loss", "test_loss"]
    discovered = []
    for row in history:
        for key in row:
            if key not in preferred and key not in discovered:
                discovered.append(key)
    fieldnames = [key for key in preferred if any(key in row for row in history)] + discovered
    with (output_dir / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)
    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, [row["train_loss"] for row in history], "-o", label="train")
    ax.plot(epochs, [row["validation_loss"] for row in history], "-o", label="validation")
    if "test_loss" in history[-1]:
        ax.axhline(history[-1]["test_loss"], color="C2", linestyle="--", label="test")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Masked normalized MSE")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "loss_curve.png", dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    validate_runtime_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    controller = RuntimeController(args.max_runtime_minutes)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    domain, spec = east_asia_025_spec()

    last_path = args.output_dir / "last_checkpoint.pt"
    best_path = args.output_dir / "best_checkpoint.pt"
    resume_path = resolve_resume_path(args)
    resume_checkpoint = (
        None
        if resume_path is None
        else torch.load(resume_path, map_location="cpu", weights_only=False)
    )

    if args.stats:
        stats = NormalizationStats.from_npz(args.stats)
    elif resume_checkpoint is not None:
        stats = NormalizationStats(
            mean=resume_checkpoint["stats_mean"].to(torch.float32),
            std=resume_checkpoint["stats_std"].to(torch.float32),
        )
        print(f"using normalization statistics from {resume_path}")
    else:
        stats = None
    train_dataset = AnalysisDataset(args.train_data, domain, spec, stats=stats)
    if stats is None:
        stats = estimate_stats(train_dataset, samples=args.stats_samples)
        stats.save_npz(args.output_dir / args.save_stats)
        train_dataset.stats = stats
    eval_dataset = AnalysisDataset(args.eval_data, domain, spec, stats=stats)

    validation_indices = split_indices(eval_dataset, str(eval_dataset.times[0]), args.validation_end)
    test_indices = split_indices(eval_dataset, args.validation_end, args.test_end)
    validation_indices = evenly_sample(validation_indices, args.validation_samples)
    test_indices = evenly_sample(test_indices, args.test_samples)
    train_indices = evenly_sample(list(range(len(train_dataset))), args.train_samples)
    rollout_validation_indices = evenly_sample(validation_indices, args.rollout_samples)
    rollout_test_indices = evenly_sample(test_indices, args.rollout_samples)
    print(
        f"split: train={len(train_indices)}/{len(train_dataset)} validation={len(validation_indices)} "
        f"test={len(test_indices)} device={device}"
    )

    validation_loader = DataLoader(
        Subset(eval_dataset, validation_indices),
        batch_size=1,
        shuffle=False,
        generator=torch.Generator().manual_seed(args.seed + 10_000_000),
    )
    test_loader = DataLoader(
        Subset(eval_dataset, test_indices),
        batch_size=1,
        shuffle=False,
        generator=torch.Generator().manual_seed(args.seed + 20_000_000),
    )
    model_config = {
        "architecture": args.architecture,
        "hidden": args.hidden,
        "processor_blocks": args.processor_blocks,
        "mesh_stride": args.mesh_stride,
        "mesh_levels": args.mesh_levels,
    }
    model = build_real_aifs(domain, spec, model_config).to(device)
    model.set_static_fields(train_dataset.static_fields)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    best_loss = float("inf")
    bad_epochs = 0
    history: list[dict[str, float]] = []
    current_epoch = 1
    samples_completed_in_epoch = 0
    train_total = 0.0
    train_count = 0
    global_step = 0
    final_evaluation_complete = False
    resumed_pending_epoch_evaluation = False
    resumed_pending_final_evaluation = False

    if resume_checkpoint is not None:
        checkpoint_config = resume_checkpoint.get("model_config", {})
        if checkpoint_config != model_config:
            raise ValueError(
                "Resume checkpoint model_config does not match the requested model: "
                f"checkpoint={checkpoint_config}, requested={model_config}"
            )
        model.load_state_dict(resume_checkpoint["model"])
        if "optimizer" in resume_checkpoint:
            optimizer.load_state_dict(resume_checkpoint["optimizer"])
        best_loss = float(
            resume_checkpoint.get(
                "best_loss", resume_checkpoint.get("validation_loss", float("inf"))
            )
        )
        bad_epochs = int(resume_checkpoint.get("bad_epochs", 0))
        history = list(resume_checkpoint.get("history", []))
        saved_progress = resume_checkpoint.get("training_state")
        if saved_progress is None:
            current_epoch = int(resume_checkpoint.get("epoch", 0)) + 1
        else:
            if int(saved_progress.get("seed", args.seed)) != args.seed:
                raise ValueError("Resume checkpoint seed does not match --seed.")
            if int(saved_progress.get("batch_size", args.batch_size)) != args.batch_size:
                raise ValueError("Resume checkpoint batch size does not match --batch-size.")
            saved_indices = list(saved_progress.get("train_indices", train_indices))
            if saved_indices != train_indices:
                raise ValueError("Resume checkpoint training split does not match current data/options.")
            current_epoch = int(saved_progress["current_epoch"])
            samples_completed_in_epoch = int(saved_progress["samples_completed_in_epoch"])
            train_total = float(saved_progress["train_total"])
            train_count = int(saved_progress["train_count"])
            global_step = int(saved_progress.get("global_step", 0))
            final_evaluation_complete = bool(
                saved_progress.get("final_evaluation_complete", False)
            )
        if samples_completed_in_epoch > len(train_indices):
            raise ValueError("Resume checkpoint position exceeds the current training split.")
        resumed_pending_epoch_evaluation = samples_completed_in_epoch == len(train_indices)
        resumed_pending_final_evaluation = (
            current_epoch > args.epochs or bad_epochs >= args.patience
        )
        restore_rng_state(resume_checkpoint.get("rng_state"))
        print(
            f"resumed {resume_path}: epoch={current_epoch} "
            f"samples={samples_completed_in_epoch}/{len(train_indices)} "
            f"global_step={global_step} best_loss={best_loss:.6f} bad_epochs={bad_epochs}"
        )
        if final_evaluation_complete:
            print("training and final evaluation are already complete")
            return

    previous_signal_handlers = {
        signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)
    }
    for signum in previous_signal_handlers:
        signal.signal(signum, controller.request_stop)

    def restore_signal_handlers() -> None:
        for signum, handler in previous_signal_handlers.items():
            signal.signal(signum, handler)

    def latest_validation_loss() -> float:
        return float(history[-1]["validation_loss"]) if history else float("inf")

    def save_last(*, final_complete: bool = False) -> None:
        last_completed_epoch = int(history[-1]["epoch"]) if history else current_epoch - 1
        save_checkpoint(
            last_path,
            model,
            train_dataset,
            stats,
            model_config,
            last_completed_epoch,
            latest_validation_loss(),
            optimizer=None if final_complete else optimizer,
            history=history,
            best_loss=best_loss,
            bad_epochs=bad_epochs,
            training_state=progress_state(
                current_epoch=current_epoch,
                samples_completed_in_epoch=samples_completed_in_epoch,
                train_total=train_total,
                train_count=train_count,
                global_step=global_step,
                train_indices=train_indices,
                args=args,
                final_evaluation_complete=final_complete,
            ),
        )

    def stop_and_save(reason: str) -> None:
        save_last()
        if history:
            write_history(args.output_dir, history)
        print(
            f"stopped safely ({reason}); checkpoint={last_path} "
            f"epoch={current_epoch} samples={samples_completed_in_epoch}/{len(train_indices)} "
            f"global_step={global_step}",
            flush=True,
        )
        restore_signal_handlers()

    training_finished = current_epoch > args.epochs or bad_epochs >= args.patience
    while not training_finished and current_epoch <= args.epochs:
        epoch = current_epoch
        if controller.stop_requested:
            stop_and_save(controller.stop_reason)
            return

        epoch_order = epoch_sample_order(train_indices, args.seed, epoch)
        remaining_indices = epoch_order[samples_completed_in_epoch:]
        train_loader = DataLoader(
            Subset(train_dataset, remaining_indices),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            generator=torch.Generator().manual_seed(args.seed + epoch + 30_000_000),
        )
        model.train()
        for batch in train_loader:
            prediction = model(batch["history"].to(device), boundary=batch["boundary"].to(device))
            loss = masked_mse(prediction, batch["target"].to(device), batch["loss_mask"].to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_total += float(loss.detach().cpu())
            train_count += 1
            batch_samples = int(batch["history"].shape[0])
            samples_completed_in_epoch += batch_samples
            global_step += 1
            step_in_epoch = (samples_completed_in_epoch + args.batch_size - 1) // args.batch_size
            total_steps = (len(train_indices) + args.batch_size - 1) // args.batch_size
            if step_in_epoch == 1 or step_in_epoch % 50 == 0:
                print(
                    f"epoch={epoch:02d} step={step_in_epoch:06d}/{total_steps:06d} "
                    f"global_step={global_step:07d} loss={loss.item():.6f}"
                )
            if (
                args.checkpoint_every_steps > 0
                and global_step % args.checkpoint_every_steps == 0
            ):
                save_last()
                print(f"[checkpoint] global_step={global_step} saved {last_path}", flush=True)
            if controller.stop_requested:
                stop_and_save(controller.stop_reason)
                return

        remaining_seconds = controller.remaining_seconds
        reserve_seconds = args.evaluation_reserve_minutes * 60.0
        if (
            remaining_seconds is not None
            and remaining_seconds < reserve_seconds
            and not resumed_pending_epoch_evaluation
        ):
            stop_and_save(
                "epoch training complete; validation deferred to preserve the runtime limit"
            )
            return

        train_loss = train_total / max(train_count, 1)
        try:
            validation_loss = evaluate(
                model, validation_loader, device, should_stop=lambda: controller.stop_requested
            )
            row = {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "validation_loss": validation_loss,
            }
            if args.rollout_every > 0 and epoch % args.rollout_every == 0:
                rollout = evaluate_rollout(
                    model,
                    eval_dataset,
                    rollout_validation_indices,
                    device,
                    args.rollout_steps,
                    args.rollout_samples,
                    args.rollout_boundary_source,
                    should_stop=lambda: controller.stop_requested,
                )
                row.update({f"validation_{key}": value for key, value in rollout.items()})
        except EvaluationInterrupted:
            stop_and_save(controller.stop_reason)
            return
        history.append(row)
        rollout_text = ""
        rollout_keys = sorted(key for key in row if key.startswith("validation_rollout_mse_t"))
        if rollout_keys:
            rollout_text = " " + " ".join(
                f"{key.removeprefix('validation_')}={row[key]:.6f}" for key in rollout_keys
            )
        print(
            f"epoch={epoch:02d} train={train_loss:.6f} "
            f"validation={validation_loss:.6f}{rollout_text}"
        )
        improved = validation_loss < best_loss
        if improved:
            best_loss = validation_loss
            bad_epochs = 0
        else:
            bad_epochs += 1

        current_epoch = epoch + 1
        samples_completed_in_epoch = 0
        train_total = 0.0
        train_count = 0
        next_state = progress_state(
            current_epoch=current_epoch,
            samples_completed_in_epoch=0,
            train_total=0.0,
            train_count=0,
            global_step=global_step,
            train_indices=train_indices,
            args=args,
        )
        if improved:
            save_checkpoint(
                best_path,
                model,
                train_dataset,
                stats,
                model_config,
                epoch,
                validation_loss,
                optimizer=optimizer,
                history=history,
                best_loss=best_loss,
                bad_epochs=bad_epochs,
                training_state=next_state,
            )
        save_last()
        write_history(args.output_dir, history)
        resumed_pending_epoch_evaluation = False

        if bad_epochs >= args.patience:
            print(f"early stopping after {bad_epochs} non-improving epoch(s)")
            training_finished = True
        elif current_epoch > args.epochs:
            training_finished = True

        if controller.stop_requested:
            stop_and_save(controller.stop_reason)
            return

    remaining_seconds = controller.remaining_seconds
    reserve_seconds = args.evaluation_reserve_minutes * 60.0
    if (
        remaining_seconds is not None
        and remaining_seconds < reserve_seconds
        and not resumed_pending_final_evaluation
    ):
        stop_and_save("training complete; final test deferred to preserve the runtime limit")
        return

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    try:
        test_loss = evaluate(
            model, test_loader, device, should_stop=lambda: controller.stop_requested
        )
        test_rollout = evaluate_rollout(
            model,
            eval_dataset,
            rollout_test_indices,
            device,
            args.rollout_steps,
            args.rollout_samples,
            args.rollout_boundary_source,
            should_stop=lambda: controller.stop_requested,
        )
    except EvaluationInterrupted:
        stop_and_save(controller.stop_reason)
        return
    history[-1]["test_loss"] = test_loss
    history[-1].update({f"test_{key}": value for key, value in test_rollout.items()})
    write_history(args.output_dir, history)
    summary = {
        "best_epoch": checkpoint["epoch"],
        "best_validation_loss": checkpoint["validation_loss"],
        "test_loss": test_loss,
        "test_rollout": test_rollout,
        "train_samples": len(train_indices),
        "available_train_samples": len(train_dataset),
        "validation_samples": len(validation_indices),
        "test_samples": len(test_indices),
        "rollout_validation_samples": len(rollout_validation_indices),
        "rollout_test_samples": len(rollout_test_indices),
        "rollout_steps": args.rollout_steps,
        "rollout_boundary_source": args.rollout_boundary_source,
        "model_config": model_config,
        "global_step": global_step,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    final_evaluation_complete = True
    save_last(final_complete=True)
    restore_signal_handlers()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
