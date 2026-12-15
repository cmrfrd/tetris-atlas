#!/usr/bin/env bash
# Verify a closed family in chunks with search-c/verify_family.c, resumably.
#
#   scripts/verify-family-chunks.sh FAMILY FIRST COUNT [CHUNK] [MAXSECS]
#
# Runs chunks FIRST..FIRST+COUNT-1 of CHUNK family lines each (default 50000). Each chunk pipes
# the strategies of `symbolic prune` (PRUNE_ROOTS = the chunk's lines, PRUNE_STREAM = a pipe, three
# threads) into `verify_family run`, which appends CHUNK_OK or CHUNK_FAIL to
# $OUT/chunk_<index>.log (default OUT: artifacts/w3/verify). A chunk with a CHUNK_OK log is
# skipped, so a rerun resumes. Stops at the first failure, and starts no new chunk after
# MAXSECS seconds (default 420). Nothing is stored but the logs.
#
#   verify_family summary FAMILY $OUT/chunk_*.log    # VERIFY_OK when every line is covered once
set -euo pipefail
FAMILY=$1 FIRST=$2 COUNT=$3 CHUNK=${4:-50000} MAXSECS=${5:-420}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BIN=${BIN:-$ROOT/artifacts/w3/bin}
OUT=${OUT:-$ROOT/artifacts/w3/verify}
THREADS=${THREADS:-3}
mkdir -p "$OUT"
LINES=$(wc -l < "$FAMILY" | tr -d ' ')
T0=$SECONDS
for ((i = FIRST; i < FIRST + COUNT; i++)); do
    START=$((i * CHUNK))
    ((START < LINES)) || break
    LOG=$(printf '%s/chunk_%04d.log' "$OUT" "$i")
    if [[ -f $LOG ]] && grep -q '^CHUNK_OK ' "$LOG"; then
        echo "chunk $i done"
        continue
    fi
    if ((SECONDS - T0 > MAXSECS)); then
        echo "time: chunk $i not started"
        break
    fi
    rm -f "$LOG"
    set +e
    (PRUNE_STREAM=/dev/fd/3 PRUNE_ROOTS=<(sed -n "$((START + 1)),$((START + CHUNK))p" "$FAMILY") \
        "$BIN/symbolic" prune -H 20 -k 127 -t "$THREADS" -y 0 -n 1 -M 6 "$FAMILY" 3>&1 1>"$LOG.prune" 2>&1) |
        "$BIN/verify_family" run "$FAMILY" "$START" "$CHUNK" "$LOG"
    rc=("${PIPESTATUS[@]}")
    set -e
    grep -E 'PRUNE_SAMPLE|PRUNE_CUT|PRUNE_STREAM' "$LOG.prune" >> "$LOG" || true
    rm -f "$LOG.prune"
    if ((rc[0] != 0 || rc[1] != 0)) || ! grep -q '^CHUNK_OK ' "$LOG"; then
        echo "chunk $i FAILED (producer exit ${rc[0]}, verifier exit ${rc[1]}); see $LOG"
        exit 1
    fi
done
