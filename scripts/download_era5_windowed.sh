#!/usr/bin/env bash
# Time-boxed, sleep-proof, resumable ERA5 downloader.
#
# Runs scripts/download_era5_east_asia.py for at most MAX_HOURS, keeping the
# Mac awake for the whole window (caffeinate). The Python downloader skips
# files that already exist, so killing it at the deadline and re-running the
# next day simply continues where it stopped.
#
# Usage:
#   bash scripts/download_era5_windowed.sh                 # 6 h window
#   MAX_HOURS=8 bash scripts/download_era5_windowed.sh     # 8 h window
#   MONTHS="1 2" MAX_HOURS=8 bash scripts/download_era5_windowed.sh
#
# Output paths derive from YEAR + MONTHS, so a new period needs no edit here:
#   MONTHS="6 7"  -> era5_1h_2026_0607/ and east_asia_1h_2026_0607.zarr
#   MONTHS="5"    -> era5_1h_2026_05/   and east_asia_1h_2026_05.zarr
#
# Env knobs: MAX_HOURS YEAR MONTHS TIME_STEP OUT_DIR ZARR RETRY_WAIT
set -uo pipefail

REPO="/Users/lees/nwp/rdps"
MAX_HOURS="${MAX_HOURS:-6}"
YEAR="${YEAR:-2026}"
MONTHS="${MONTHS:-6 7}"
TIME_STEP="${TIME_STEP:-1h}"

# Period tag: "0607" for a span, "05" for a single month (matches the naming
# already used by era5_1h_2026_05 / east_asia_1h_2026_05.zarr).
_M_FIRST=$(echo $MONTHS | awk '{printf "%02d", $1}')
_M_LAST=$(echo $MONTHS | awk '{printf "%02d", $NF}')
if [ "$_M_FIRST" = "$_M_LAST" ]; then
    PERIOD="${YEAR}_${_M_FIRST}"
else
    PERIOD="${YEAR}_${_M_FIRST}${_M_LAST}"
fi

OUT_DIR="${OUT_DIR:-$REPO/era5_1h_${PERIOD}}"
ZARR="${ZARR-$REPO/east_asia_1h_${PERIOD}.zarr}"   # set ZARR="" to skip the merge
RETRY_WAIT="${RETRY_WAIT:-120}"   # seconds to wait after a failed attempt
DRY_RUN="${DRY_RUN:-0}"           # 1 = plan only, never contact CDS (for testing)
DAY_END="${DAY_END:-}"            # cap days at 1..N (partial ERA5T month, e.g. 17)

DAY_END_FLAG=""
[ -n "$DAY_END" ] && DAY_END_FLAG="--day-end $DAY_END"

# Plain string, not an array: bash 3.2 (macOS default) + `set -u` treats an
# empty array expansion as an unbound variable.
DRY_FLAG=""
[ "$DRY_RUN" = "1" ] && DRY_FLAG="--dry-run"

PY="$(command -v python3)"
SCRIPT="$REPO/scripts/download_era5_east_asia.py"
LOG="$REPO/era5_${PERIOD}_download.log"

# How many .nc files a complete run should leave behind, using the same chunk
# arithmetic as download_era5_east_asia.py (5 pressure vars over 13 levels,
# 8 surface vars, both auto-split to stay under --max-fields-per-request).
EXPECTED=$("$PY" -c '
import calendar, sys, math
year, step, months = int(sys.argv[1]), sys.argv[2], [int(m) for m in sys.argv[3].split()]
day_end = int(sys.argv[4]) or None
hours = {"1h": 24, "3h": 8, "6h": 4}[step]
press_days = max(1, 1700 // (13 * hours))
surf_days = max(1, 1700 // (8 * hours))
total = 0
for m in months:
    d = calendar.monthrange(year, m)[1]
    if day_end:
        d = min(d, day_end)
    total += 5 * math.ceil(d / press_days) + math.ceil(d / surf_days)
print(total)
' "$YEAR" "$TIME_STEP" "$MONTHS" "${DAY_END:-0}" 2>/dev/null || echo "?")

export PYTHONUNBUFFERED=1
export TQDM_DISABLE=1          # keep tqdm progress bars out of the log

DEADLINE=$(( $(date +%s) + ${MAX_SECONDS:-$(( MAX_HOURS * 3600 ))} ))

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }

mkdir -p "$OUT_DIR"

# Single instance: a launchd-triggered window must not collide with one that is
# still running (both would fight over the same .partial temp files).
RUNNING="$(pgrep -f "bash .*download_era5_windowed\.sh$" 2>/dev/null | grep -vx "$$" || true)"
if [ -n "$RUNNING" ]; then
    log "another window is already running (pid $(echo $RUNNING | tr '\n' ' ')) - exiting"
    exit 0
fi

# Hold idle/system/disk sleep off for as long as this script lives.
caffeinate -ims -w $$ &
CAFFEINATE_PID=$!
disown "$CAFFEINATE_PID" 2>/dev/null || true
trap 'kill "$CAFFEINATE_PID" 2>/dev/null' EXIT

log "=== window start: max ${MAX_HOURS}h, deadline $(date -r "$DEADLINE" '+%F %T') ==="
log "year=$YEAR months=[$MONTHS] step=$TIME_STEP out=$OUT_DIR expected=$EXPECTED files"

# Run the downloader in the background and kill it when the budget runs out.
# Returns 124 on timeout, otherwise the downloader's own exit status.
run_once() {
    "$PY" "$SCRIPT" \
        --year-start "$YEAR" \
        --months $MONTHS \
        --time-step "$TIME_STEP" \
        --output-dir "$OUT_DIR" $DAY_END_FLAG $DRY_FLAG >>"$LOG" 2>&1 &
    local child=$!
    while kill -0 "$child" 2>/dev/null; do
        if [ "$(date +%s)" -ge "$DEADLINE" ]; then
            log "time budget reached - stopping downloader (pid $child)"
            # Children first: once the parent dies its children are reparented
            # to launchd and `pkill -P` can no longer find them.
            pkill -TERM -P "$child" 2>/dev/null
            kill -TERM "$child" 2>/dev/null
            sleep 10
            kill -KILL "$child" 2>/dev/null
            pkill -KILL -P "$child" 2>/dev/null
            wait "$child" 2>/dev/null
            return 124
        fi
        sleep 10
    done
    wait "$child"
}

status=1
attempt=0
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    attempt=$(( attempt + 1 ))
    log "attempt #$attempt"
    run_once
    status=$?
    if [ "$status" -eq 0 ]; then
        log "downloader finished: all requested files present"
        break
    fi
    if [ "$status" -eq 124 ]; then
        break
    fi
    remaining=$(( DEADLINE - $(date +%s) ))
    [ "$remaining" -le 0 ] && break
    wait_s=$(( RETRY_WAIT < remaining ? RETRY_WAIT : remaining ))
    log "downloader exited with status $status (CDS/network hiccup); retrying in ${wait_s}s"
    sleep "$wait_s"
done

log "files in $OUT_DIR: $(find "$OUT_DIR" -name '*.nc' -type f 2>/dev/null | wc -l | tr -d ' ') / $EXPECTED expected"
log "size: $(du -sh "$OUT_DIR" | cut -f1)"

if [ "$status" -eq 0 ] && [ -n "$ZARR" ]; then
    log "=== all months downloaded - merging to $ZARR (not time-boxed) ==="
    "$PY" "$SCRIPT" \
        --year-start "$YEAR" \
        --months $MONTHS \
        --time-step "$TIME_STEP" \
        --output-dir "$OUT_DIR" \
        --zarr "$ZARR" \
        --dry-run >>"$LOG" 2>&1
    log "zarr merge exited with status $?"
elif [ "$status" -eq 0 ]; then
    log "=== all months downloaded, zarr merge skipped (ZARR unset) ==="
else
    log "=== window ended, downloads incomplete - re-run this script to continue ==="
fi

log "=== window done ==="
