#!/bin/sh
# Fixed reference controls and corrupted receipts. The Bend checker
# recomputes closure or descent and never reads the producer's graph.
set -eu
. "$(dirname -- "$0")/common.sh"
dir="$REPO_DIR/artifacts/viability"
tmp=$(mktemp -d "$dir/controls.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
ulimit -t 120
run="$dir/run"
check="$dir/check"

expect() {
    code=$1
    message=$2
    shift 2
    rc=0
    "$@" >"$tmp/result" 2>&1 || rc=$?
    if [ "$rc" != "$code" ] || ! grep -Fq "$message" "$tmp/result"; then
        echo "Expected exit $code and '$message' from $*" >&2
        head -c 600 "$tmp/result" >&2
        exit 1
    fi
}

# All three rows of exact locations plus the skyline identify each board.
"$run" oi concrete refill lower boards >"$tmp/exact"
"$run" oi concrete refill upper boards >"$tmp/upper"
"$run" oi cells7 refill lower boards >"$tmp/cells"
cmp "$tmp/exact" "$tmp/upper"
cmp "$tmp/exact" "$tmp/cells"
test "$(wc -l <"$tmp/exact")" -eq 8275
expect 0 'boards=8275 last_draws=0 errors=0' "$check" oi concrete refill "$tmp/exact"

# Learn with a floor flag before using any hand-supplied partition.
"$run" oi 1 draw lower classes >"$tmp/floor"
expect 0 'boards=28 last_draws=56 errors=0' "$check" oi 1 draw "$tmp/floor"
printf '0 7\n96 7\n' >"$tmp/pair"
expect 0 'boards=2 last_draws=4 errors=0' "$check" oi 1 draw "$tmp/pair"
printf '0 1\n96 7\n' >"$tmp/bad"
expect 1 'rejected closure' "$check" oi 1 draw "$tmp/bad"
printf '0 7\n' >"$tmp/bad"
expect 1 'rejected closure' "$check" oi 1 draw "$tmp/bad"

for timing in draw refill; do
    "$run" oi paired "$timing" lower classes >"$tmp/paired"
    expect 0 'verified closure from empty boards=81 ' "$check" oi paired "$timing" "$tmp/paired"
done
"$run" oi separation refill lower classes >"$tmp/sep"
expect 0 'boards=2 last_draws=0 errors=0' "$check" oi separation refill "$tmp/sep"
"$run" oi separation draw lower classes >"$tmp/draw"
test ! -s "$tmp/draw"
expect 1 'rejected closure' "$check" oi separation draw "$tmp/draw"

for entry in '0 7' '96 8' '96 0' '96 overflow' '96 7 1' '9999999 7' '4294967296 7'; do
    printf '0 7\n%s\n' "$entry" >"$tmp/bad"
    expect 2 '' "$check" oi 1 draw "$tmp/bad"
done
printf '0 7%61s96 7\n' '' >"$tmp/bad"
expect 2 'class row too long' "$check" oi 1 draw "$tmp/bad"

# Rank zero is implicit. Removing the root's positive rank must fail.
expect 1 'UNKNOWN' "$run" oi 1 ranks
"$run" ot cells3 ranks >"$tmp/ranks"
expect 0 'root_rank=24 boards=923521 last_draws=0 errors=0' "$check" ot cells3 ranks "$tmp/ranks"
sed '1d' "$tmp/ranks" >"$tmp/bad"
expect 1 'errors=1' "$check" ot cells3 ranks "$tmp/bad"
echo 'Viability controls passed'
