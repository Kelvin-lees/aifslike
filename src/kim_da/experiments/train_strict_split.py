"""Train, validate, and test Regional AIFS with a strict chronological split."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from kim_da.real_world import AnalysisDataset, NormalizationStats, RealRegionalAIFS, east_asia_025_spec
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
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--output-dir", type=Path, default=Path("strict_split_run"))
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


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


@torch.no_grad()
def evaluate(model: RealRegionalAIFS, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0.0
    count = 0
    for batch in loader:
        prediction = model(batch["history"].to(device), boundary=batch["boundary"].to(device))
        loss = masked_mse(prediction, batch["target"].to(device), batch["loss_mask"].to(device))
        total += float(loss.cpu())
        count += 1
    return total / max(count, 1)


def save_checkpoint(
    path: Path,
    model: RealRegionalAIFS,
    dataset: AnalysisDataset,
    stats: NormalizationStats,
    model_config: dict[str, int],
    epoch: int,
    validation_loss: float,
) -> None:
    torch.save(
        {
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
        },
        path,
    )


def write_history(output_dir: Path, history: list[dict[str, float]]) -> None:
    fieldnames = list(history[0].keys())
    if any("test_loss" in row for row in history) and "test_loss" not in fieldnames:
        fieldnames.append("test_loss")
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
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    domain, spec = east_asia_025_spec()

    stats = NormalizationStats.from_npz(args.stats) if args.stats else None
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
    print(
        f"split: train={len(train_indices)}/{len(train_dataset)} validation={len(validation_indices)} "
        f"test={len(test_indices)} device={device}"
    )

    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    validation_loader = DataLoader(Subset(eval_dataset, validation_indices), batch_size=1, shuffle=False)
    test_loader = DataLoader(Subset(eval_dataset, test_indices), batch_size=1, shuffle=False)
    model_config = {
        "hidden": args.hidden,
        "processor_blocks": args.processor_blocks,
        "mesh_stride": args.mesh_stride,
        "mesh_levels": args.mesh_levels,
    }
    model = RealRegionalAIFS(domain, spec, **model_config).to(device)
    model.set_static_fields(train_dataset.static_fields)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    best_loss = float("inf")
    bad_epochs = 0
    history: list[dict[str, float]] = []
    best_path = args.output_dir / "best_checkpoint.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        count = 0
        for step, batch in enumerate(train_loader, 1):
            prediction = model(batch["history"].to(device), boundary=batch["boundary"].to(device))
            loss = masked_mse(prediction, batch["target"].to(device), batch["loss_mask"].to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach().cpu())
            count += 1
            if step == 1 or step % 50 == 0:
                print(f"epoch={epoch:02d} step={step:06d}/{len(train_loader):06d} loss={loss.item():.6f}")
        train_loss = total / max(count, 1)
        validation_loss = evaluate(model, validation_loader, device)
        row = {"epoch": float(epoch), "train_loss": train_loss, "validation_loss": validation_loss}
        history.append(row)
        print(f"epoch={epoch:02d} train={train_loss:.6f} validation={validation_loss:.6f}")
        if validation_loss < best_loss:
            best_loss = validation_loss
            bad_epochs = 0
            save_checkpoint(best_path, model, train_dataset, stats, model_config, epoch, validation_loss)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stopping after {bad_epochs} non-improving epoch(s)")
                break
        write_history(args.output_dir, history)

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    test_loss = evaluate(model, test_loader, device)
    history[-1]["test_loss"] = test_loss
    write_history(args.output_dir, history)
    summary = {
        "best_epoch": checkpoint["epoch"],
        "best_validation_loss": checkpoint["validation_loss"],
        "test_loss": test_loss,
        "train_samples": len(train_indices),
        "available_train_samples": len(train_dataset),
        "validation_samples": len(validation_indices),
        "test_samples": len(test_indices),
        "model_config": model_config,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
