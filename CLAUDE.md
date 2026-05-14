# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A MacBook-scale research prototype for **Regional AIFS** (ECMWF AI for Science) weather forecasting combined with **differentiable 4D-Var satellite data assimilation**. The model uses graph neural networks (message-passing via convolution) with PyTorch autograd enabling end-to-end differentiability for assimilation.

## Installation & Setup

```bash
# Recommended: virtual environment
python3 -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"

# Alternative: local user install
bash scripts/install_local.sh
bash scripts/check_local.sh

# Required PYTHONPATH if not installed as package
export PYTHONPATH="/Users/lees/nwp/rdps/src:${PYTHONPATH:-}"
```

## Running Experiments

```bash
# Toy training on synthetic data (~2–5 min on MacBook M1)
python -m kim_da.experiments.train_toy --steps 100 --ny 32 --nx 48 --hidden 64

# Toy 4D-Var assimilation with synthetic satellite obs
python -m kim_da.experiments.assimilate_toy --outer-steps 80 --ny 32 --nx 48

# Real East Asia training (requires analysis Zarr)
python -m kim_da.experiments.train_real --data /path/to/east_asia_analysis.zarr --steps 1000

# Real East Asia 4D-Var (requires trained checkpoint)
python -m kim_da.experiments.assimilate_real \
    --data /path/to/east_asia_analysis.zarr \
    --checkpoint real_regional_aifs.pt \
    --window-steps 4 --outer-steps 60

# Wrapper that sets PYTHONPATH automatically
bash scripts/run_local.sh -m kim_da.experiments.train_toy --steps 50
```

## Testing

No test suite exists yet. `pytest` is declared as a dev dependency. To run tests once added:
```bash
pytest                                    # all tests
pytest tests/test_module.py::test_name   # single test
```

## Architecture

The codebase has two parallel layers — a **toy prototype** and a **real-world extension** — with a planned migration path to ECMWF's Anemoi framework.

### Toy Prototype (`src/kim_da/`)

| Module | Purpose |
|--------|---------|
| `regional_aifs/model.py` | `RegionalAIFS`: encoder–processor–decoder GNN; `ConvMessageBlock` for local message passing via 3×3 conv |
| `regional_aifs/grid.py` | `RegionalGrid`: domain lat/lon bounds and static features |
| `synthetic.py` | Synthetic wave+blob initial states; Laplacian/advection toy dynamics |
| `obs.py` | `DifferentiableRadianceOperator`: satellite brightness temperature simulator (AMSU-A, MHS, IASI-like) with Gaussian vertical weighting — fully differentiable |
| `assimilation.py` | `fourdvar_optimize()`: LBFGS minimization of background + observation cost function |

### Real-World Extension (`src/kim_da/real_world/`)

| Module | Purpose |
|--------|---------|
| `config.py` | `EastAsiaDomain` (0.25°, 15–60N/90–170E), `RealAtmosphereSpec` (73 channels: 5 upper-air vars × 13 levels + 8 surface) |
| `model.py` | `RealRegionalAIFS`: adds dilation cycles, boundary blending, increment prediction |
| `dataset.py` | `AnalysisDataset` for NetCDF/Zarr; `NormalizationStats` per-channel mean/std with NPZ persistence |
| `radiance.py` | `PressureLevelRadianceOperator`: realistic observation operator for real pressure-level data (pre-RTTOV/CRTM) |
| `static.py` | Lat/lon trig features, lateral boundary masks |
| `assimilation.py` | 4D-Var adapted for the real 73-channel state vector |

### Key Design Points

- **Fully differentiable pipeline**: model rollout + observation operators both support `torch.autograd`, enabling 4D-Var without a tangent linear model.
- **Phased replacement**: `anemoi_bridge.py` is a migration checklist — toy → real → Anemoi. Each layer is designed to be swapped out.
- **Configuration-driven**: `configs/local_regional_aifs.yaml` (toy) and `configs/east_asia_real.yaml` (real) define domain, state variables, and hyperparameters.
- **MacBook-scale defaults**: 32×48 synthetic grid, `hidden=64`, `batch_size=2` fit on 16–24 GB unified memory.

### Data Flow (Toy)

```
synthetic.py → initial state (B, C, H, W)
    → RegionalAIFS.rollout() → forecast trajectory
    → DifferentiableRadianceOperator → simulated BTs
    → fourdvar_optimize() → optimized x0 via LBFGS
```

## Documentation

- `docs/implementation_plan.md` — 6-stage Korean-language roadmap (toy → Anemoi)
- `docs/real_east_asia_extension.md` — Korean-language guide for toy → real extension and Anemoi conversion
