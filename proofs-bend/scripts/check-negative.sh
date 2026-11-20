#!/bin/sh
set -eu
. "$(dirname -- "$0")/common.sh"

scratch=$(mktemp -d "$REPO_DIR/artifacts/bend-negative.XXXXXX")
# Retain the exact rejected inputs and diagnostics under ignored artifacts/.
cat > "$scratch/false.bend" <<'BEND'
import Base
law false_equality:
  {0n == 1n : Nat}
def false_equality():
  {==}
BEND
cat > "$scratch/open.bend" <<'BEND'
import Base
law open_claim:
  {0n == 0n : Nat}
BEND
cat > "$scratch/unsafe.bend" <<'BEND'
import Base
@unsafe def loop(n: Nat) -> Nat:
  loop(n)
BEND
for name in false open unsafe; do
    if python3 "$PROJECT_DIR/scripts/check.py" "$scratch/$name.bend" --check-only > "$scratch/$name.log" 2>&1; then
        echo "ERROR: checker accepted negative control $name ($scratch)." >&2
        exit 1
    fi
    if ! grep -q 'SOME PROOFS FAIL' "$scratch/$name.log"; then
        cat "$scratch/$name.log" >&2
        echo "ERROR: $name failed without a proof rejection ($scratch)." >&2
        exit 1
    fi
    echo "Rejected negative control: $name"
done
