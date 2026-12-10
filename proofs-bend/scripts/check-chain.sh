#!/bin/sh
# Check the link proofs and the chain file one at a time under the heavy
# budget. Each evaluates a whole strategy table, so the routine budget of
# check-entries.sh is too small. Usage: check-chain.sh ENTRY...
set -eu
. "$(dirname -- "$0")/common.sh"
logs="$REPO_DIR/artifacts/chain-check"
mkdir -p "$logs"
for entry in "$@"; do
    log="$logs/$(basename "$entry" .bend).log"
    if "$PROJECT_DIR/scripts/check.sh" "$entry" --check-only --heavy > "$log" 2>&1; then
        echo "ok   $entry (heavy)"
    else
        echo "FAIL $entry (heavy)"
        cat "$log"
        exit 1
    fi
done
