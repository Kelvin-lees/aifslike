# Automatic-Differentiation 4D-Var

The operational prototype is implemented in
`src/kim_da/real_world/assimilation.py`. It optimizes a normalized initial-state
increment through the frozen Regional AIFS forecast model:

```text
J(x0) = 0.5 mean(((x0 - xb) / sigma_b)^2)
      + 0.5 mean(((H(M(x0)) - y) / sigma_o)^2)
```

## Correctness safeguards

- Only the initial-state control increment receives gradients. Model parameters
  are frozen during assimilation and restored afterward.
- Observation cost is weighted by the number of scalar observations, not by the
  number of observation batches.
- The radiance proxy denormalizes the model state before applying physical-unit
  observation operators.
- Initial-time-only and empty observation windows are supported.
- Land SST points are excluded from the control vector.
- Cost history contains the initial cost and the cost after every LBFGS update.
- Regional future lateral boundaries can be supplied independently from the
  optimized initial state.

## Verification

```bash
PYTHONPATH=src python3 -m pytest tests/test_real_fourdvar.py -q -W error
```

The tests compare autograd against a centered finite difference, verify cost
reduction, check observation-count weighting, and ensure model gradients do not
remain after assimilation.

## OSE example

```bash
PYTHONPATH=src python3 -m kim_da.experiments.assimilate_real \
  --data east_asia_1h_2025.zarr \
  --checkpoint strict_split_run/best_checkpoint.pt \
  --time-index 6000 --window-steps 4 --outer-steps 20 \
  --obs-points 100 --instruments amsua mhs \
  --save-analysis analysis_4dvar.pt
```

This command remains an observing-system experiment generated from ERA5 truth.
Actual satellite assimilation still requires real radiance readers, QC, bias
correction, and a validated RTTOV/CRTM or differentiable surrogate operator.
