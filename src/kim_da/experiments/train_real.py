"""Train a real-data regional forecast model.

Dependencies: Python 3.9+; torch, numpy, xarray, and a NetCDF/Zarr backend.
External commands/modules: none. Preflight: ``python3 -c "import torch,xarray"``.
Example: ``python3 -m kim_da.experiments.train_real --data analysis.zarr``.
"""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from kim_da.real_world import AnalysisDataset, build_real_aifs, east_asia_025_spec
from kim_da.real_world.dataset import NormalizationStats, estimate_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the real East Asia regional AIFS prototype.")
    parser.add_argument(
        "--data",
        required=True,
        nargs="+",
        help="One or more NetCDF/Zarr analysis datasets (e.g. one zarr per year). "
        "Multiple are concatenated along time; pairs spanning gaps are skipped.",
    )
    parser.add_argument("--stats", default=None, help="Optional NPZ normalization statistics.")
    parser.add_argument("--save-stats", default=None, help="Write estimated stats to this NPZ path.")
    parser.add_argument("--stats-samples", type=int, default=256,
                        help="Time samples used when estimating normalization statistics.")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument(
        "--architecture",
        choices=("explicit_graph_gnn", "legacy_grid_mesh_gnn"),
        default="explicit_graph_gnn",
    )
    parser.add_argument("--processor-blocks", type=int, default=8)
    parser.add_argument("--mesh-stride", type=int, default=4)
    parser.add_argument("--mesh-levels", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--checkpoint", default="real_regional_aifs.pt")
    parser.add_argument("--checkpoint-every", type=int, default=2500,
                        help="Save an intermediate checkpoint every N steps (0 to disable). "
                        "Intermediate files are written as <checkpoint stem>_step<NNNNN>.pt.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    domain, spec = east_asia_025_spec()
    stats = NormalizationStats.from_npz(args.stats) if args.stats else None
    dataset = AnalysisDataset(args.data, domain, spec, stats=stats)
    if stats is None:
        stats = estimate_stats(dataset, samples=args.stats_samples)
        dataset.stats = stats
        if args.save_stats:
            stats.save_npz(args.save_stats)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_config = {
        "architecture": args.architecture,
        "hidden": args.hidden,
        "processor_blocks": args.processor_blocks,
        "mesh_stride": args.mesh_stride,
        "mesh_levels": args.mesh_levels,
    }
    model = build_real_aifs(domain, spec, model_config).to(device)
    model.set_static_fields(dataset.static_fields)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    def save_checkpoint(path: str, step: int) -> None:
        torch.save(
            {
                "model": model.state_dict(),
                "domain": domain,
                "spec": spec,
                "stats_mean": stats.mean,
                "stats_std": stats.std,
                "model_config": model_config,
                "data_paths": [str(p) for p in dataset.paths],
                "dt_hours": spec.dt_hours,
                "step": step,
            },
            path,
        )

    ckpt_stem = Path(args.checkpoint)

    step = 0
    while step < args.steps:
        for batch in loader:
            history = batch["history"].to(device)
            target = batch["target"].to(device)
            boundary = batch["boundary"].to(device)
            loss_mask = batch["loss_mask"].to(device)
            prediction = model(history, boundary=boundary)
            squared_error = (prediction - target) ** 2
            loss = (squared_error * loss_mask).sum() / loss_mask.sum().clamp_min(1.0)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step == 1 or step % 20 == 0:
                print(f"step={step:06d} loss={loss.item():.6f}")
            if args.checkpoint_every > 0 and step % args.checkpoint_every == 0 and step < args.steps:
                interim = str(ckpt_stem.with_name(f"{ckpt_stem.stem}_step{step:05d}.pt"))
                save_checkpoint(interim, step)
                print(f"[checkpoint] step {step}: saved {interim}", flush=True)
            if step >= args.steps:
                break

    save_checkpoint(args.checkpoint, step)
    print(f"saved {args.checkpoint}")


if __name__ == "__main__":
    main()
