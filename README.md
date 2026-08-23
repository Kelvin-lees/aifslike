# Regional AIFS Prototype for Local Research

> **Canonical repository:** `/Users/lees/nwp/rdps` is the maintained project.
> The sibling `rdps2` directory is a historical working copy. Its compatible
> 3-year/20k checkpoint and validation logs have been consolidated under
> `artifacts/three_year_20k/`. See
> [`docs/consolidation_report.md`](docs/consolidation_report.md) before starting
> new training or assimilation work.

This repository contains a MacBook-scale prototype for a regional AIFS-like model
and differentiable 4D-Var satellite data assimilation experiments.

The implementation is intentionally small:

- `regional_aifs`: a lightweight explicit-edge graph/message-passing forecast
  model on a limited-area latitude-longitude grid.
- `obs`: differentiable microwave/IR-style radiance observation operators for
  AMSU-A, MHS, and IASI-like channels.
- `assimilation`: an autograd 4D-Var loop that optimizes the initial state.
- `experiments`: runnable toy training and assimilation scripts.

The code is designed to run first on synthetic data, then be replaced module by
module with Anemoi datasets, graphs, training, and inference components.

For real East Asia experiments, see
[`docs/real_east_asia_extension.md`](docs/real_east_asia_extension.md). The
real-data path adds pressure-level atmospheric channels, surface fields, lateral
boundary forcing, NetCDF/Zarr loading, and differentiable satellite radiance
operators.

For the staged development workflow, validation gates, and remaining work, see
[`docs/development_workflow.md`](docs/development_workflow.md).
For the `rdps`/`rdps2` lineage comparison, current AIFS/Anemoi gap analysis, and
the canonical next steps, see
[`docs/consolidation_report.md`](docs/consolidation_report.md).
For the explicit graph topology, model factory, checkpoint compatibility, and
boundary-source contract, see
[`docs/explicit_graph_architecture.md`](docs/explicit_graph_architecture.md).
For the corrected automatic-differentiation 4D-Var implementation and checks,
see [`docs/autograd_4dvar.md`](docs/autograd_4dvar.md).
For direct L1B radiance assimilation preprocessing and the RTTOV 14 integration
contract, see
[`docs/satellite_l1b_rttov_strategy.md`](docs/satellite_l1b_rttov_strategy.md).

## Quick Start

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
python -m kim_da.experiments.train_toy --steps 100
python -m kim_da.experiments.assimilate_toy --outer-steps 80
```

## Run Without A Virtual Environment

If you want to use the local machine Python directly, install dependencies into
the user site and register this project as an editable package:

```bash
cd "/Users/lees/nwp/rdps"
bash scripts/install_local.sh
bash scripts/check_local.sh
```

You can then run experiments with system `python3`:

```bash
python3 -m kim_da.experiments.train_toy --steps 50
python3 -m kim_da.experiments.train_real --data /path/to/east_asia_analysis.zarr --steps 50
```

If `kim_da` is not found in a new shell, run:

```bash
export PYTHONPATH="/Users/lees/nwp/rdps/src:${PYTHONPATH:-}"
```

or use the wrapper:

```bash
bash scripts/run_local.sh -m kim_da.experiments.train_toy --steps 50
```

For a 24 GB RAM MacBook, start with `--ny 32 --nx 48 --hidden 64`. Increase only
after the toy workflow is stable.
