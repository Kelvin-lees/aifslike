from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from kim_da.satellite import (
    ATOVS_INSTRUMENTS,
    L1BVariableMap,
    RadianceQCConfig,
    apply_qc,
    read_l1b_netcdf,
    thin_observations,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--instrument", required=True, help="e.g. amsua or mhs")
    p.add_argument("--satellite", required=True, help="e.g. metop-b or noaa-19")
    p.add_argument("--values-variable", default="brightness_temperature")
    p.add_argument("--channel-variable", default="channel")
    p.add_argument("--latitude-variable", default="latitude")
    p.add_argument("--longitude-variable", default="longitude")
    p.add_argument("--time-variable", default="time")
    p.add_argument("--sensor-zenith-variable", default="sensor_zenith_angle")
    p.add_argument("--lat-min", type=float, default=15.0)
    p.add_argument("--lat-max", type=float, default=60.0)
    p.add_argument("--lon-min", type=float, default=90.0)
    p.add_argument("--lon-max", type=float, default=170.0)
    p.add_argument("--start-time", default=None)
    p.add_argument("--end-time", default=None)
    p.add_argument("--max-zenith", type=float, default=55.0)
    p.add_argument("--channels", type=int, nargs="+", default=None)
    p.add_argument("--spatial-thin-deg", type=float, default=0.5)
    p.add_argument("--time-thin-minutes", type=int, default=60)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    mapping = L1BVariableMap(
        values=args.values_variable,
        channel=args.channel_variable,
        latitude=args.latitude_variable,
        longitude=args.longitude_variable,
        time=args.time_variable,
        sensor_zenith=args.sensor_zenith_variable,
    )
    observations = read_l1b_netcdf(
        args.input,
        instrument=args.instrument,
        satellite=args.satellite,
        variable_map=mapping,
    )
    channels = args.channels
    if channels is None and args.instrument.lower() in ATOVS_INSTRUMENTS:
        channels = list(ATOVS_INSTRUMENTS[args.instrument.lower()].initial_channels)
    if channels is not None:
        available = set(int(channel) for channel in observations.channels)
        selected = [channel for channel in channels if channel in available]
        if not selected:
            raise ValueError(f"None of requested channels {channels} are available in {sorted(available)}.")
        observations = observations.select_channels(selected)
    preset = ATOVS_INSTRUMENTS.get(args.instrument.lower())
    if preset is not None:
        preset_errors = dict(zip(preset.initial_channels, preset.error_std_k, strict=True))
        observations = replace(
            observations,
            error_std=np.asarray(
                [
                    preset_errors.get(int(channel), float(error))
                    for channel, error in zip(observations.channels, observations.error_std, strict=True)
                ],
                dtype=np.float32,
            ),
        )
    qc = RadianceQCConfig(
        lat_min=args.lat_min,
        lat_max=args.lat_max,
        lon_min=args.lon_min,
        lon_max=args.lon_max,
        start_time=np.datetime64(args.start_time) if args.start_time else None,
        end_time=np.datetime64(args.end_time) if args.end_time else None,
        max_sensor_zenith_deg=args.max_zenith,
    )
    accepted, counts = apply_qc(observations, qc)
    thinned = thin_observations(accepted, args.spatial_thin_deg, args.time_thin_minutes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    thinned.save_npz(args.output)
    summary = {**counts, "after_thinning": thinned.nobs, "channels": thinned.channels.tolist()}
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
