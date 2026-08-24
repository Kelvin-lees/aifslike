#!/usr/bin/env python3
"""Download ERA5 reanalysis fields for the East Asia regional AIFS prototype.

Produces NetCDF files (one per pressure variable per month + one surface file
per month) via the Copernicus CDS API, then optionally merges them into a
single Zarr store with the schema expected by
``kim_da.real_world.AnalysisDataset``.

Strategy
--------
The new CDS-Beta cost model multiplies the number of returned fields by the
spatial extent. For the East Asia 0.25° box (181x321 grid points), bundling
all 5 pressure variables x 13 levels in a single request exceeds the limit
even at 6-hourly cadence. This script therefore:

1. Splits pressure-level requests **by single variable** (z, t, q, u, v).
2. Optionally splits each request further by day chunks via
   ``--max-fields-per-request`` if needed (auto for hourly cadence).
3. Keeps surface variables bundled (8 vars x 1 level is small enough).
4. Lets ``merge_to_zarr`` glob and combine all resulting files at the end.

Prerequisites
-------------
1. ``python3 -m pip install --user cdsapi xarray netcdf4 zarr dask``
2. CDS API key in ``~/.cdsapirc``::

       url: https://cds.climate.copernicus.eu/api
       key: <UID>:<API-KEY>

3. Accept the ERA5 license once on the CDS website (per dataset).

Examples
--------
One year, 6-hourly, then convert to Zarr::

    python scripts/download_era5_east_asia.py \\
        --year-start 2023 \\
        --output-dir era5_east_asia \\
        --zarr east_asia.zarr
"""
from __future__ import annotations

import argparse
import calendar
import sys
from pathlib import Path

PRESSURE_LEVELS = [
    "1000", "925", "850", "700", "600", "500",
    "400", "300", "250", "200", "150", "100", "50",
]

# (CDS long name, ERA5 short name used in filenames)
PRESSURE_VARIABLES: list[tuple[str, str]] = [
    ("geopotential", "z"),
    ("temperature", "t"),
    ("specific_humidity", "q"),
    ("u_component_of_wind", "u"),
    ("v_component_of_wind", "v"),
]

SURFACE_VARIABLES = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "mean_sea_level_pressure",
    "surface_pressure",
    "total_column_water_vapour",
    "sea_surface_temperature",
]

TIME_STEPS = {
    "1h": [f"{h:02d}:00" for h in range(24)],
    "3h": [f"{h:02d}:00" for h in range(0, 24, 3)],
    "6h": [f"{h:02d}:00" for h in range(0, 24, 6)],
}

HOURS_PER_DAY = {"1h": 24, "3h": 8, "6h": 4}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download ERA5 reanalysis over the East Asia regional AIFS domain.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--year-start", type=int, required=True)
    p.add_argument("--year-end", type=int, default=None,
                   help="Inclusive end year; defaults to --year-start (single year).")
    p.add_argument("--months", type=int, nargs="+", default=list(range(1, 13)),
                   help="Months to download (1..12).")
    p.add_argument("--output-dir", type=Path, default=Path("./era5_east_asia"))
    p.add_argument("--time-step", choices=list(TIME_STEPS), default="6h")
    p.add_argument("--area-north", type=float, default=60.0)
    p.add_argument("--area-west", type=float, default=90.0)
    p.add_argument("--area-south", type=float, default=15.0)
    p.add_argument("--area-east", type=float, default=170.0)
    p.add_argument("--grid", type=float, default=0.25, help="Output grid spacing (degrees).")
    p.add_argument("--pressure-only", action="store_true", help="Skip surface downloads.")
    p.add_argument("--surface-only", action="store_true", help="Skip pressure-level downloads.")
    p.add_argument("--overwrite", action="store_true",
                   help="Re-download even if the target file already exists.")
    p.add_argument("--zarr", type=Path, default=None,
                   help="If set, merge all downloaded files into this Zarr store.")
    p.add_argument("--dry-run", action="store_true",
                   help="List what would be downloaded without contacting CDS.")
    p.add_argument("--max-fields-per-request", type=int, default=1700,
                   help="Auto-chunk so each request stays under this many fields. "
                        "Default 1700 is calibrated so that 6h x full-month x 1-variable "
                        "(1,560 fields, known to pass CDS-Beta) is a single shot, while "
                        "1h auto-splits to ~5 days per chunk (also ~1,560 fields). "
                        "Lower this if CDS keeps rejecting with 'cost limits exceeded'.")
    p.add_argument("--days-per-request", type=int, default=None,
                   help="Force a specific day chunk size per request (overrides auto).")
    p.add_argument("--day-end", type=int, default=None,
                   help="Only request days 1..N of each requested month. Use for the most "
                        "recent month, which ERA5T covers only partially (~5 day lag): "
                        "without it the trailing chunks are empty requests that CDS rejects.")
    p.add_argument("--extra-dir", type=Path, nargs="+", default=[],
                   help="Additional directories to include when building --zarr, so months "
                        "downloaded into separate directories merge into one store.")
    args = p.parse_args()
    if args.pressure_only and args.surface_only:
        p.error("--pressure-only and --surface-only are mutually exclusive")
    if args.year_end is None:
        args.year_end = args.year_start
    if args.year_end < args.year_start:
        p.error("--year-end must be >= --year-start")
    return args


def _days_in_month(year: int, month: int, day_end: int | None = None) -> list[str]:
    last = calendar.monthrange(year, month)[1]
    if day_end is not None:
        last = min(last, day_end)
    return [f"{d:02d}" for d in range(1, last + 1)]


def _auto_days_per_request(time_step: str, n_vars: int, n_levels: int, max_fields: int) -> int:
    fields_per_day = n_vars * n_levels * HOURS_PER_DAY[time_step]
    return max(1, max_fields // fields_per_day)


def _day_chunks(year: int, month: int, days_per_request: int,
                day_end: int | None = None) -> list[list[str]]:
    days = _days_in_month(year, month, day_end)
    if days_per_request <= 0 or days_per_request >= len(days):
        return [days]
    return [days[i:i + days_per_request] for i in range(0, len(days), days_per_request)]


def _retrieve(client, dataset: str, request: dict, target: Path, dry_run: bool) -> None:
    var_label = request["variable"] if isinstance(request["variable"], str) else ",".join(request["variable"][:2]) + (
        "..." if isinstance(request["variable"], list) and len(request["variable"]) > 2 else ""
    )
    print(f"[download] {dataset} {request['year']}-{request['month']} "
          f"days={request['day'][0]}..{request['day'][-1]} var={var_label} -> {target}")
    if dry_run:
        return
    tmp = target.with_suffix(target.suffix + ".partial")
    tmp.unlink(missing_ok=True)
    try:
        client.retrieve(dataset, request, str(tmp))
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.rename(target)


def _base_request(days: list[str], year: int, month: int, args: argparse.Namespace) -> dict:
    return {
        "product_type": "reanalysis",
        "format": "netcdf",
        "year": str(year),
        "month": f"{month:02d}",
        "day": days,
        "time": TIME_STEPS[args.time_step],
        "area": [args.area_north, args.area_west, args.area_south, args.area_east],
        "grid": [args.grid, args.grid],
    }


def _download_one(
    client,
    dataset: str,
    target: Path,
    request: dict,
    days_per_request: int,
    year: int,
    month: int,
    args: argparse.Namespace,
) -> None:
    if target.exists() and not args.overwrite:
        print(f"[skip] {target}")
        return

    chunks = _day_chunks(year, month, days_per_request, args.day_end)
    if len(chunks) == 1:
        request["day"] = chunks[0]
        _retrieve(client, dataset, request, target, args.dry_run)
        return

    print(f"[plan] {target.name}: {len(chunks)} chunks (~{len(chunks[0])} days each)")
    for idx, days in enumerate(chunks):
        sub = target.parent / f"{target.stem}_part{idx:02d}.nc"
        if sub.exists() and not args.overwrite:
            print(f"[skip] {sub}")
            continue
        chunk_request = dict(request, day=days)
        _retrieve(client, dataset, chunk_request, sub, args.dry_run)


def download_pressure(client, year: int, month: int, args: argparse.Namespace) -> None:
    days_per_request = args.days_per_request or _auto_days_per_request(
        args.time_step, n_vars=1, n_levels=len(PRESSURE_LEVELS),
        max_fields=args.max_fields_per_request,
    )
    for long_name, short_name in PRESSURE_VARIABLES:
        target = args.output_dir / f"pressure_{short_name}_{year}{month:02d}.nc"
        request = _base_request([], year, month, args)
        request["variable"] = [long_name]
        request["pressure_level"] = PRESSURE_LEVELS
        _download_one(
            client, "reanalysis-era5-pressure-levels",
            target, request, days_per_request, year, month, args,
        )


def download_surface(client, year: int, month: int, args: argparse.Namespace) -> None:
    target = args.output_dir / f"surface_{year}{month:02d}.nc"
    days_per_request = args.days_per_request or _auto_days_per_request(
        args.time_step, n_vars=len(SURFACE_VARIABLES), n_levels=1,
        max_fields=args.max_fields_per_request,
    )
    request = _base_request([], year, month, args)
    request["variable"] = SURFACE_VARIABLES
    _download_one(
        client, "reanalysis-era5-single-levels",
        target, request, days_per_request, year, month, args,
    )


def merge_to_zarr(args: argparse.Namespace) -> None:
    try:
        import xarray as xr
    except ImportError as exc:
        raise SystemExit("xarray is required for --zarr; pip install xarray netcdf4 zarr dask") from exc

    search_dirs = [args.output_dir, *args.extra_dir]
    pressure_files: list[Path] = []
    surface_files: list[Path] = []
    for d in search_dirs:
        p_here = sorted(d.glob("pressure_*.nc"))
        s_here = sorted(d.glob("surface_*.nc"))
        if len(search_dirs) > 1:
            print(f"[zarr] {d}: {len(p_here)} pressure + {len(s_here)} surface")
        pressure_files.extend(p_here)
        surface_files.extend(s_here)
    if not pressure_files and not surface_files:
        print("[zarr] nothing to merge")
        return

    print(f"[zarr] merging {len(pressure_files)} pressure + {len(surface_files)} surface files")
    parts = []
    if pressure_files:
        parts.append(xr.open_mfdataset(pressure_files, combine="by_coords"))
    if surface_files:
        parts.append(xr.open_mfdataset(surface_files, combine="by_coords"))
    ds = xr.merge(parts) if len(parts) > 1 else parts[0]

    renames = {}
    if "valid_time" in ds.dims and "time" not in ds.dims:
        renames["valid_time"] = "time"
    if "pressure_level" in ds.dims and "level" not in ds.dims:
        renames["pressure_level"] = "level"
    if renames:
        print(f"[zarr] renaming dims: {renames}")
        ds = ds.rename(renames)

    # Recent dates can be served as preliminary ERA5T. The CDS API may expose
    # this as an `expver` dimension (e.g. 1=final ERA5, 5=ERA5T) whose members
    # are NaN-padded over disjoint time spans. Collapse it by preferring the
    # real (non-NaN) value at each point so a recent/held-out month merges
    # cleanly regardless of field sign.
    if "expver" in ds.dims:
        print(f"[zarr] collapsing expver dimension {list(ds['expver'].values)} (ERA5/ERA5T)")
        members = [ds.isel(expver=i) for i in range(ds.sizes["expver"])]
        ds = members[0]
        for member in members[1:]:
            ds = ds.combine_first(member)

    for aux in ("number", "expver", "surface"):
        if aux in ds.coords:
            ds = ds.drop_vars(aux, errors="ignore")

    # ERA5T's leading edge is ragged: the newest hours land variable by variable
    # (e.g. u/v through 08:00 while z/t/q stop at 07:00). Combining by coords
    # then NaN-pads the trailing steps of whichever variables lag behind, so
    # trim back to the last hour that every variable actually covers.
    if "time" in ds.dims and ds.sizes["time"] > 1:
        tail = min(48, ds.sizes["time"])
        sub = ds.isel(time=slice(-tail, None))
        complete = None
        for var in sub.data_vars.values():
            dims = [d for d in var.dims if d != "time"]
            if not dims:
                continue
            ok = var.notnull().any(dim=dims)
            complete = ok if complete is None else (complete & ok)
        if complete is not None:
            good = complete.values
            keep = len(good)
            while keep > 0 and not good[keep - 1]:
                keep -= 1
            dropped = len(good) - keep
            if dropped:
                ds = ds.isel(time=slice(0, ds.sizes["time"] - dropped))
                print(f"[zarr] dropped {dropped} ragged ERA5T tail step(s); "
                      f"store now ends at {str(ds.time.values[-1])[:16]}")

    ds = ds.astype("float32")
    chunks: dict[str, int] = {}
    if "time" in ds.dims:
        chunks["time"] = 24
    if "level" in ds.dims:
        chunks["level"] = -1
    if "latitude" in ds.dims:
        chunks["latitude"] = -1
    if "longitude" in ds.dims:
        chunks["longitude"] = -1
    ds = ds.chunk(chunks)

    print(f"[zarr] writing {args.zarr}")
    args.zarr.parent.mkdir(parents=True, exist_ok=True)
    ds.to_zarr(args.zarr, mode="w", consolidated=True)
    print(f"[zarr] done: {args.zarr}")


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        client = None
    else:
        try:
            import cdsapi
        except ImportError:
            print("cdsapi is required. Install with: python3 -m pip install --user cdsapi", file=sys.stderr)
            return 1
        client = cdsapi.Client()

    for year in range(args.year_start, args.year_end + 1):
        for month in args.months:
            if not args.surface_only:
                download_pressure(client, year, month, args)
            if not args.pressure_only:
                download_surface(client, year, month, args)

    if args.zarr:
        merge_to_zarr(args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
