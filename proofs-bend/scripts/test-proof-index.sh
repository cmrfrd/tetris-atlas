#!/bin/sh
# Self-test for proof-index.sh: a same-file law is listed once with its file,
# body and statement, and a query that matches nothing prints nothing and
# exits 0.
set -eu
cd -- "$(dirname -- "$0")/.."

fail() {
    echo "test-proof-index: $1" >&2
    exit 1
}

out=$(./scripts/proof-index.sh wins_every_move) || fail "wins_every_move query exited nonzero"
entries=$(printf '%s\n' "$out" | awk '
$3 == "wins_every_move" && $1 ~ /^Proofs\/EveryMove\.bend:[0-9]+$/ && $2 ~ /^Proofs\/EveryMove\.bend:[0-9]+$/ { n++ }
END { print n + 0 }
')
[ "$entries" = 1 ] || fail "expected one wins_every_move entry in Proofs/EveryMove.bend, found $entries"
printf '%s\n' "$out" | grep -q '^    law wins_every_move:$' || fail "wins_every_move statement missing"

out=$(./scripts/proof-index.sh "every rotation at every column") || fail "guarantee query exited nonzero"
printf '%s\n' "$out" | grep -q '  wins_every_move$' || fail "guarantee text does not match wins_every_move"

out=$(./scripts/proof-index.sh "zzq no such law qzz") || fail "nonsense query exited nonzero"
[ -z "$out" ] || fail "nonsense query listed laws"

echo "test-proof-index: ok"
