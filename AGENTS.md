# Repository Guidelines

## Project Structure & Module Organization

Core Python code lives under `src/kim_da/`. The top-level modules implement the
toy differentiable forecast and 4D-Var workflow. `regional_aifs/` contains the
limited-area model and grid, while `real_world/` contains East Asia datasets,
configuration, radiance operators, and assimilation code. Runnable entry points
belong in `src/kim_da/experiments/`.

Configuration files live in `configs/`, supporting documentation in `docs/`,
and setup/download helpers in `scripts/`. Large local artifacts such as
`*.zarr`, `*.nc`, `*.npz`, `*.pt`, ERA5 directories, logs, and generated
forecast images should not be committed.

## Build, Test, and Development Commands

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"                         # editable development install
python -m kim_da.experiments.train_toy --steps 100
python -m kim_da.experiments.assimilate_toy --outer-steps 80
bash scripts/check_local.sh                     # verify local imports and Torch
pytest                                          # run the test suite when present
```

For system-Python workflows, `bash scripts/run_local.sh -m
kim_da.experiments.train_toy --steps 50` sets `PYTHONPATH` automatically.
Real-data experiments require a NetCDF or Zarr path and may need the
`real-data` optional dependencies.

## Coding Style & Naming Conventions

Use Python 3.9+ syntax, four-space indentation, type annotations, and concise
docstrings for public or non-obvious behavior. Follow existing conventions:
`snake_case` for functions, variables, and modules; `PascalCase` for classes;
and `UPPER_CASE` for constants. Keep tensor shapes and units explicit in names,
docstrings, or nearby comments. Prefer small, differentiable PyTorch operations
in model and assimilation paths.

## Testing Guidelines

`pytest` is the declared test framework, but no committed `tests/` suite exists
yet. Add tests under `tests/` using names such as `test_assimilation.py` and
`test_background_cost`. Cover tensor shapes, finite outputs, gradients, and
small synthetic workflows; avoid tests that require downloading ERA5 data.

## Commit & Pull Request Guidelines

The history currently uses short, imperative summaries, for example
`Initial commit: regional AIFS prototype with 4D-Var and ERA5 downloader`.
Keep each commit focused and explain behavioral or configuration changes in the
body when needed. Pull requests should summarize the change, list verification
commands, identify required data/configuration, and include plots or metrics
when forecast or assimilation behavior changes.
