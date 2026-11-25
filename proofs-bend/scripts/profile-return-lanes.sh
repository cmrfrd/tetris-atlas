#!/bin/sh
# Run one isolated process per lane to measure its actual CPU time.
set -eu
. "$(dirname -- "$0")/common.sh"

fuel=${1:-32}
beam=${2:-4}
cpu_seconds=${BEND_DIAG_CPU_SECONDS:-60}
case "$fuel:$beam:$cpu_seconds" in
    *[!0-9:]*|:*|*::*|*:) echo "expected integer fuel, beam and CPU limit" >&2; exit 2 ;;
esac
if [ "$fuel" -eq 0 ] || [ "$cpu_seconds" -eq 0 ]; then
    echo "fuel and CPU limit must be positive" >&2
    exit 2
fi

mkdir -p "$REPO_DIR/artifacts"
directory=$(mktemp -d "$REPO_DIR/artifacts/return-lane-profile.XXXXXX")
binary="$directory/return-diagnostics"
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/RunReturnDiagnostics.bend" -o "$binary"
printf 'receipt_dir=%s fuel=%s beam=%s cpu_limit_per_lane=%s\n' "$directory" "$fuel" "$beam" "$cpu_seconds"

failed=0
lane=0
for piece in O I S Z T L J; do
    lane=$((lane + 1))
    log="$directory/$piece.log"
    result=0
    (
        ulimit -t "$cpu_seconds"
        exec /usr/bin/time -p "$binary" "$fuel" "$beam" "$lane" +RTS --threads 1
    ) > "$log" 2>&1 || result=$?
    printf 'lane=%s exit=%s receipt=%s\n' "$piece" "$result" "$log"
    if [ "$result" -ne 0 ]; then failed=1; fi
    awk '/^(real|user|sys) / { print }' "$log"
done
exit "$failed"
