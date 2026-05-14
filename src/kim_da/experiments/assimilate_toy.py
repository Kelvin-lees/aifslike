import argparse

import torch

from kim_da.assimilation import ObservationBatch, fourdvar_optimize
from kim_da.obs import DifferentiableRadianceOperator, default_instruments
from kim_da.regional_aifs import RegionalAIFS, RegionalGrid
from kim_da.synthetic import make_sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ny", type=int, default=32)
    parser.add_argument("--nx", type=int, default=48)
    parser.add_argument("--variables", type=int, default=7)
    parser.add_argument("--history", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--window-steps", type=int, default=4)
    parser.add_argument("--outer-steps", type=int, default=80)
    parser.add_argument("--obs-points", type=int, default=96)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    grid = RegionalGrid(args.ny, args.nx)
    model = RegionalAIFS(grid, variables=args.variables, history=args.history, hidden=args.hidden).to(device)
    truth = make_sequence(1, args.variables, args.ny, args.nx, args.window_steps + 1, device=device)
    background_history = torch.cat(
        [
            truth[:, : args.history - 1],
            truth[:, :1] + 0.7 * torch.randn_like(truth[:, :1]),
        ],
        dim=1,
    )

    obs_operator = DifferentiableRadianceOperator()
    instruments = default_instruments(device=torch.device(device))
    points = torch.stack(
        [
            torch.randint(0, args.ny, (args.obs_points,), device=device),
            torch.randint(0, args.nx, (args.obs_points,), device=device),
        ],
        dim=1,
    )
    observations = []
    for time_index in range(args.window_steps + 1):
        instrument = instruments["amsua" if time_index % 2 == 0 else "iasi"]
        values = obs_operator.observe(truth[:, time_index], instrument, points)
        values = values + instrument.error_std * torch.randn_like(values)
        observations.append(
            ObservationBatch(
                time_index=time_index,
                instrument=instrument,
                points_yx=points,
                values=values.detach(),
                error_std=instrument.error_std,
            )
        )

    xb_rmse = torch.sqrt(torch.mean((background_history[:, -1] - truth[:, 0]) ** 2)).item()
    analysis, costs = fourdvar_optimize(
        model=model,
        background_history=background_history,
        observations=observations,
        window_steps=args.window_steps,
        outer_steps=args.outer_steps,
    )
    xa_rmse = torch.sqrt(torch.mean((analysis - truth[:, 0]) ** 2)).item()
    print(f"background_rmse={xb_rmse:.4f}")
    print(f"analysis_rmse={xa_rmse:.4f}")
    print(f"initial_cost={costs[0]:.4f} final_cost={costs[-1]:.4f}")


if __name__ == "__main__":
    main()

