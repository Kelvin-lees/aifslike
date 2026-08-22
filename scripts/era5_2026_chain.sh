#!/usr/bin/env bash
# Finish out ERA5 2026 and collect every month into one Zarr store.
#
#   1. wait for the download window that is currently in flight (2026-06/07)
#   2. download 2026-08 up to the last ERA5T day (DAY_END, default 17)
#   3. merge 2026-01..08 from all four download directories into
#      east_asia_1h_2026.zarr, then verify it
#
# Each step is gated on the previous one being complete, so a short window or a
# CDS outage stops the chain instead of building a Zarr with holes in it.
#
#   nohup bash scripts/era5_2026_chain.sh > /dev/null 2>&1 &
set -uo pipefail

REPO="/Users/lees/nwp/rdps"
LOG="$REPO/era5_2026_chain.log"
DAY_END="${DAY_END:-17}"          # last ERA5T day available for 2026-08
AUG_HOURS="${AUG_HOURS:-8}"
PY="$(command -v python3)"

D_0104="$REPO/era5_1h_2026_0104"  # Jan-Apr  146 files
D_05="$REPO/era5_1h_2026"         # May       39 files
D_0607="$REPO/era5_1h_2026_0607"  # Jun-Jul   73 files
D_08="$REPO/era5_1h_2026_08"      # Aug 1-17  23 files
ZARR="$REPO/east_asia_1h_2026.zarr"

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
count() { find "$1" -name '*.nc' -type f 2>/dev/null | wc -l | tr -d ' '; }

# Keep the Mac awake for the whole chain, the merge included: a sleep in the
# middle of writing ~48G of Zarr would leave a corrupt store behind.
caffeinate -ims -w $$ &
CAFFEINATE_PID=$!
disown "$CAFFEINATE_PID" 2>/dev/null || true
trap 'kill "$CAFFEINATE_PID" 2>/dev/null' EXIT

log "=== chain start (day_end=$DAY_END) ==="

# --- 1. wait for the in-flight window ------------------------------------
if pgrep -f "bash .*download_era5_windowed\.sh$" >/dev/null 2>&1; then
    log "waiting for the running download window to finish"
    while pgrep -f "bash .*download_era5_windowed\.sh$" >/dev/null 2>&1; do
        sleep 60
    done
fi
log "2026-06/07: $(count "$D_0607") / 73 files"
if [ "$(count "$D_0607")" -lt 73 ]; then
    log "STOP: 06/07 is incomplete - re-run its window before the chain"
    exit 1
fi

# --- 2. August, capped at the last available ERA5T day -------------------
log "=== 2026-08 window (day-end $DAY_END, max ${AUG_HOURS}h) ==="
MONTHS=8 DAY_END="$DAY_END" MAX_HOURS="$AUG_HOURS" ZARR="" \
    bash "$REPO/scripts/download_era5_windowed.sh"
log "2026-08: $(count "$D_08") / 23 files"
if [ "$(count "$D_08")" -lt 23 ]; then
    log "STOP: 08 is incomplete - re-run with MONTHS=8 DAY_END=$DAY_END before merging"
    exit 1
fi

# --- 3. one Zarr for the whole year --------------------------------------
log "=== merging $(( $(count "$D_0104") + $(count "$D_05") + $(count "$D_0607") + $(count "$D_08") )) files into $ZARR ==="
"$PY" "$REPO/scripts/download_era5_east_asia.py" \
    --year-start 2026 --months 1 2 3 4 5 6 7 8 --time-step 1h \
    --output-dir "$D_0104" \
    --extra-dir "$D_05" "$D_0607" "$D_08" \
    --zarr "$ZARR" --dry-run >>"$LOG" 2>&1
merge_status=$?
log "merge exited with status $merge_status"
[ "$merge_status" -ne 0 ] && { log "STOP: merge failed"; exit 1; }

# --- 4. verify what was written ------------------------------------------
log "=== verifying $ZARR ==="
"$PY" - "$ZARR" >>"$LOG" 2>&1 <<'EOF'
import sys, numpy as np, pandas as pd, xarray as xr
ds = xr.open_zarr(sys.argv[1], consolidated=True)
t = pd.to_datetime(ds.time.values)
step = np.unique(np.diff(t.values))
print("dims:", dict(ds.sizes))
print("vars:", sorted(ds.data_vars))
print("time:", str(t[0])[:16], "->", str(t[-1])[:16], "| steps:", len(t))
# Self-consistent: how many hourly steps the covered span implies. Do not hard
# code a total - ERA5T decides where the newest month actually ends.
hours = int((t[-1] - t[0]).total_seconds() // 3600) + 1
print("no gaps:", len(t) == hours, f"({len(t)} of {hours} hours in range)")
print("uniform 1h spacing:", len(step) == 1 and step[0] == np.timedelta64(1, "h"))
v = ds["t"].isel(level=0)
for i, label in ((0, "first"), (len(t) // 2, "middle"), (len(t) - 1, "last")):
    s = v.isel(time=i).values
    print(f"t(1000hPa) {label}: min {np.nanmin(s):.1f} max {np.nanmax(s):.1f} NaN={bool(np.isnan(s).any())}")
EOF
log "verification exited with status $?"
log "size: $(du -sh "$ZARR" | cut -f1)"
log "=== chain done ==="
