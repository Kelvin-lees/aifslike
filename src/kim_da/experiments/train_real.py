import argparse

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from kim_da.real_world import AnalysisDataset, RealRegionalAIFS, east_asia_025_spec
from kim_da.real_world.dataset import NormalizationStats, estimate_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the real East Asia regional AIFS prototype.")
    parser.add_argument("--data", required=True, help="NetCDF or Zarr analysis dataset.")
    parser.add_argument("--stats", default=None, help="Optional NPZ normalization statistics.")
    parser.add_argument("--save-stats", default=None, help="Write estimated stats to this NPZ path.")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--checkpoint", default="real_regional_aifs.pt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    domain, spec = east_asia_025_spec()
    stats = NormalizationStats.from_npz(args.stats) if args.stats else None
    dataset = AnalysisDataset(args.data, domain, spec, stats=stats)
    if stats is None:
        stats = estimate_stats(dataset, samples=32)
        dataset.stats = stats
        if args.save_stats:
            stats.save_npz(args.save_stats)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = RealRegionalAIFS(domain, spec, hidden=args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    step = 0
    while step < args.steps:
        for batch in loader:
            history = batch["history"].to(device)
            target = batch["target"].to(device)
            boundary = batch["boundary"].to(device)
            prediction = model(history, boundary=boundary)
            loss = F.mse_loss(prediction, target)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step == 1 or step % 20 == 0:
                print(f"step={step:06d} loss={loss.item():.6f}")
            if step >= args.steps:
                break

    torch.save(
        {
            "model": model.state_dict(),
            "domain": domain,
            "spec": spec,
            "stats_mean": stats.mean,
            "stats_std": stats.std,
        },
        args.checkpoint,
    )
    print(f"saved {args.checkpoint}")


if __name__ == "__main__":
    main()

