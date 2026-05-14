import argparse

import torch
from torch.nn import functional as F

from kim_da.regional_aifs import RegionalAIFS, RegionalGrid
from kim_da.synthetic import make_sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ny", type=int, default=32)
    parser.add_argument("--nx", type=int, default=48)
    parser.add_argument("--variables", type=int, default=7)
    parser.add_argument("--history", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    grid = RegionalGrid(args.ny, args.nx)
    model = RegionalAIFS(
        grid=grid,
        variables=args.variables,
        history=args.history,
        hidden=args.hidden,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for step in range(1, args.steps + 1):
        seq = make_sequence(args.batch_size, args.variables, args.ny, args.nx, args.history + 1, device=device)
        x = seq[:, : args.history]
        target = seq[:, args.history]
        pred = model(x)
        loss = F.mse_loss(pred, target)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 10 == 0:
            print(f"step={step:04d} loss={loss.item():.6f}")


if __name__ == "__main__":
    main()

