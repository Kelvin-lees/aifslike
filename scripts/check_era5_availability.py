#!/usr/bin/env python3
"""Ask CDS how far ERA5/ERA5T actually reaches for one month.

ERA5T runs a few days behind real time and its newest day is usually partial,
so before downloading a recent month you want to know the last hour that is
really there. This sends one deliberately tiny request (1 variable, 1 hour per
day, a single grid box) and reports which days came back.

    python3 scripts/check_era5_availability.py --year 2026 --month 8
"""
from __future__ import annotations

import argparse
import calendar
import tempfile
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--month", type=int, required=True)
    p.add_argument("--hourly", action="store_true",
                   help="Also probe every hour of the last available day, to find "
                        "the exact final hour (a second, equally small request).")
    args = p.parse_args()

    import cdsapi
    import numpy as np
    import xarray as xr

    c = cdsapi.Client(quiet=True, progress=False)
    ndays = calendar.monthrange(args.year, args.month)[1]
    box = [37, 127, 36, 128]  # one small box; the point is the time axis

    def probe(days: list[str], times: list[str]) -> xr.Dataset:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "probe.nc"
            c.retrieve("reanalysis-era5-single-levels", {
                "product_type": "reanalysis", "format": "netcdf",
                "variable": ["2m_temperature"],
                "year": str(args.year), "month": f"{args.month:02d}",
                "day": days, "time": times,
                "area": box, "grid": [0.25, 0.25],
            }, str(target))
            return xr.open_dataset(target).load()

    def times_with_data(ds: xr.Dataset) -> np.ndarray:
        tname = "valid_time" if "valid_time" in ds.dims else "time"
        v = ds["t2m"]
        other = [d for d in v.dims if d != tname]
        keep = v.notnull().any(dim=other) if other else v.notnull()
        return ds[tname].values[keep.values]

    try:
        ds = probe([f"{d:02d}" for d in range(1, ndays + 1)], ["00:00"])
    except Exception as exc:  # noqa: BLE001 - surface whatever CDS said
        print(f"probe failed: {type(exc).__name__}: {exc}")
        return 1

    got = times_with_data(ds)
    if len(got) == 0:
        print(f"{args.year}-{args.month:02d}: no data available yet")
        return 0

    last_day = int(str(got[-1])[8:10])
    print(f"{args.year}-{args.month:02d}: days 01..{last_day:02d} available "
          f"of {ndays} ({len(got)} days returned)")
    if "expver" in ds.coords:
        print(f"  expver: {np.unique(ds['expver'].values)}  (0001=final ERA5, 0005=ERA5T)")

    complete = last_day == ndays
    if args.hourly or not complete:
        hourly = probe([f"{last_day:02d}"], [f"{h:02d}:00" for h in range(24)])
        ht = times_with_data(hourly)
        print(f"  day {last_day:02d}: hours {str(ht[0])[11:16]}..{str(ht[-1])[11:16]} "
              f"({len(ht)} of 24)")
        if len(ht) < 24:
            print(f"  -> newest day is PARTIAL; use --day-end {last_day} and expect the "
                  f"merge to trim the ragged tail")

    if complete:
        print(f"  -> the month is complete: download it without --day-end")
    else:
        print(f"  -> use --day-end {last_day}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
