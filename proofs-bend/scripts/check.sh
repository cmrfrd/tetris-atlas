#!/bin/sh
# Limit each ordinary or kernel Bend check to 20 CPU and 60 wall seconds.
set -eu
. "$(dirname -- "$0")/common.sh"

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "usage: check.sh FILE [--check-only|--verdict]" >&2
    exit 2
fi
entry=$1
mode=${2:---check-only}
case "$mode" in
    --check-only|--verdict) ;;
    *) echo "invalid check mode: $mode" >&2; exit 2 ;;
esac

mkdir -p "$REPO_DIR/artifacts"
log=$(mktemp "$REPO_DIR/artifacts/bend-check.XXXXXX")
(
    ulimit -t 20
    exec "$PROJECT_DIR/scripts/bend" "$entry" "$mode" > "$log" 2>&1
) &
checker=$!
(
    sleep 60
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
