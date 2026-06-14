# L1B Radiance Assimilation and RTTOV 14 Strategy

## Strategy review

The target architecture is valid with one important correction: do not retrieve
temperature or humidity from L1B radiances before 4D-Var. Retrievals discard
information and introduce correlated retrieval errors. Direct radiance
assimilation keeps the calibrated L1B brightness temperature/radiance as `y`
and evaluates:

```text
model state x -> RTTOV14 H(x) -> simulated radiance/BT -> y - H(x)
```

RTTOV is a forward radiative-transfer model, not the retrieval step. ATOVS is an
instrument suite; start with AMSU-A temperature-sounding channels and MHS
humidity-sounding channels, then add HIRS/IASI after the microwave pipeline is
validated.

## Implemented boundaries

- `satellite/observations.py`: provider-independent swath schema and compressed
  NPZ intermediate format.
- `satellite/l1b.py`: configurable reader for provider-decoded L1B NetCDF.
- `satellite/qc.py`: domain/time/zenith/value/provider-flag QC and spatial/time
  thinning.
- `satellite/instruments.py`: conservative initial AMSU-A/MHS channel and error
  configurations that must be tuned with platform-specific monitoring.
- `satellite/rttov.py`: model-state profile extraction, RTTOV14 backend boundary,
  and PyTorch backward using RTTOV K-matrix Jacobians.
- `experiments/preprocess_l1b.py`: preprocessing command-line entry point.

Raw NOAA CLASS binary, EUMETSAT EPS, or BUFR products must be decoded with the
provider's supported decoder before using the generic NetCDF reader. Once a
sample file is available, define and test its exact `L1BVariableMap`; do not
guess variable names or scale factors.

## RTTOV 14 connection contract

Install RTTOV 14 separately under its license and obtain coefficient files for
the exact platform/instrument. Configure `RTTOV14Backend` with two local wrapper
callables:

1. `forward_runner`: returns simulated BT/radiance `[profile, channel]`.
2. `k_runner`: returns temperature, humidity, and surface Jacobians.

The K Jacobians are required because a normal RTTOV Fortran/Python call is
outside the PyTorch autograd graph. `DifferentiableRTTOV` uses them during
backward propagation. The included `MockRTTOVBackend` verifies this integration
without an RTTOV installation.

As of June 2026, NWP SAF identifies RTTOV v14.1 as the current RTTOV v14
release. Use the exact v14.1 user guide, supported-platform list, coefficient
files, atlases, and known bug-fix list for the local installation.

## Required profile and observation work

Before real assimilation:

- Convert model specific humidity to the exact RTTOV gas-unit convention.
- Add skin temperature, 2 m temperature/humidity, 10 m winds, surface pressure,
  land/sea/ice type, elevation, emissivity/atlas inputs, and satellite geometry.
- Confirm pressure-level ordering and top-of-atmosphere coverage.
- Apply instrument channel selection, scan-position bias correction, gross
  checks, cloud/precipitation screening, blacklist rules, and observation-error
  tuning.
- Validate simulated-minus-observed distributions before enabling 4D-Var.
- Start with clear-sky microwave channels; all-sky and infrared assimilation
  require substantially more surface, cloud, and bias treatment.

## Preprocessing example

```bash
PYTHONPATH=src python3 -m kim_da.experiments.preprocess_l1b \
  --input /path/to/provider_decoded_mhs_l1b.nc \
  --output observations/mhs_20250101.npz \
  --instrument mhs --satellite metop-b \
  --values-variable brightness_temperature \
  --sensor-zenith-variable sensor_zenith_angle
```

Inspect the generated JSON QC summary and NPZ before assimilation.

Official references:

- [NWP SAF RTTOV overview](https://nwp-saf.eumetsat.int/site/software/rttov/)
- [NWP SAF RTTOV v14](https://nwp-saf.eumetsat.int/site/software/rttov/rttov-v14/)
- [NWP SAF AAPP](https://nwp-saf.eumetsat.int/site/software/aapp/)
