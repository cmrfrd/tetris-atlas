#!/bin/sh
# Bound CPU and wall time independently for each Bend check.
set -eu
. "$(dirname -- "$0")/common.sh"

if [ "$#" -lt 1 ] || [ "$#" -gt 3 ]; then
    echo "usage: check.sh FILE [--check-only|--verdict] [--extended|--long|--heavy|--roof-composed|--roof-physical|--roof-rank]" >&2
    exit 2
fi
entry=$1
mode=${2:---check-only}
case "$mode" in
    --check-only|--verdict) ;;
    *) echo "invalid check mode: $mode" >&2; exit 2 ;;
esac
case "${3-}" in
    '') cpu_limit=20; wall_limit=60 ;;
    --extended) cpu_limit=60; wall_limit=120 ;;
    --long) cpu_limit=90; wall_limit=180 ;;
    --heavy) cpu_limit=330; wall_limit=420 ;;
    --roof-composed) cpu_limit=600; wall_limit=750 ;;
    --roof-physical) cpu_limit=1200; wall_limit=1500 ;;
    --roof-rank) cpu_limit=1800; wall_limit=2250 ;;
    *) echo "invalid check budget: $3" >&2; exit 2 ;;
esac

mkdir -p "$REPO_DIR/artifacts"
log=$(mktemp "$REPO_DIR/artifacts/bend-check.XXXXXX")
(
    ulimit -t "$cpu_limit"
    exec "$PROJECT_DIR/scripts/bend" "$entry" "$mode" > "$log" 2>&1
) &
checker=$!
(
    sleep "$wall_limit"
    kill "$checker" 2>/dev/null || :
) &
watchdog=$!

status=0
wait "$checker" || status=$?
kill "$watchdog" 2>/dev/null || :
wait "$watchdog" 2>/dev/null || :
cat "$log"
if [ "$status" -eq 0 ] && grep -Fxq 'ALL PROOFS CHECK' "$log"; then
    rm -f "$log"
    exit 0
fi
echo "Bend check failed or exceeded a resource limit; log: $log" >&2
exit 1
