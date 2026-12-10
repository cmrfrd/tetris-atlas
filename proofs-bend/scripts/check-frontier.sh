#!/bin/sh
# Gate for the open infinite-play frontier.
#   1. The root claim and the game definitions match frontier.lock.
#   2. Holes appear only in the frontier file, and nothing imports it.
#   3. The frontier file has exactly as many holes as OBLIGATIONS.md has
#      open leaves, and the checker reports those holes and nothing else.
#      With no open leaves the frontier file must check outright.
# The routine `make check` is a separate requirement of `make frontier`.
set -eu
. "$(dirname -- "$0")/common.sh"
cd "$PROJECT_DIR"

frontier=Proofs/InfinitePlay.bend
fail() { echo "frontier gate: $*" >&2; exit 1; }

# 1. Frozen root and game.
actual=$(./scripts/frontier-digest.sh) || fail "could not compute digests"
[ "$actual" = "$(cat frontier.lock)" ] ||
    fail "root statement or game definitions differ from frontier.lock"

# 2. Hole placement. A hole is `?name` at the start of a term.
stray=$(grep -rnE '(^|[^A-Za-z0-9_)])\?[A-Za-z_]' --include='*.bend' . | grep -v "^./$frontier:" || :)
[ -z "$stray" ] || fail "holes outside $frontier:
$stray"
named=$(grep -nE '(^|[^A-Za-z0-9_)])\?[A-Za-z_]' "$frontier" | grep -v '?TODO' || :)
[ -z "$named" ] || fail "only ?TODO holes are allowed in $frontier:
$named"
importers=$(grep -rln 'InfinitePlay\.bend' --include='*.bend' . || :)
[ -z "$importers" ] || fail "files import the frontier:
$importers"

# 3. Hole count against the obligation tree.
open=$(awk -F'|' '
    /<!-- frontier-tree:begin -->/ {on=1; next}
    /<!-- frontier-tree:end -->/ {on=0}
    on && NF > 5 {
        kind=$4; status=$5
        gsub(/^[ \t]+|[ \t]+$/, "", kind); gsub(/^[ \t]+|[ \t]+$/, "", status)
        if (kind == "leaf" && status == "open") count++
    }
    END {print count + 0}' OBLIGATIONS.md)
holes=$(grep -c '?TODO' "$frontier" || :)
[ "$holes" -eq "$open" ] ||
    fail "$frontier has $holes holes but OBLIGATIONS.md lists $open open leaves"

log=$(mktemp "$REPO_DIR/artifacts/frontier-check.XXXXXX")
status=0
./scripts/check.sh "$frontier" --check-only --heavy > "$log" 2>&1 || status=$?
report=$(grep -v '^Bend check failed or exceeded a resource limit' "$log" || :)
if [ "$open" -eq 0 ]; then
    [ "$status" -eq 0 ] || { cat "$log" >&2; fail "no open leaves, but $frontier does not check"; }
    rm -f "$log"
    echo "FRONTIER CLOSED: $frontier checks with no holes"
    exit 0
fi
noun=TODOs
[ "$open" -ne 1 ] || noun=TODO
expected="SOME PROOFS FAIL
Error: $open $noun found.
The code is incomplete, and not a valid proof yet."
if [ "$report" != "$expected" ]; then
    cat "$log" >&2
    fail "$frontier must fail with exactly $open holes and no other error"
fi
rm -f "$log"
echo "FRONTIER OK: $open open leaves, $open holes, no other error"
