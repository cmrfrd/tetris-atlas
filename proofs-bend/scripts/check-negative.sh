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
cat > "$scratch/fuel.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
def board_of(pair: G.Board & Nat) -> G.Board:
  (board, count) = pair
  board
law insufficient_fuel:
  {G.full_rows(board_of(G.clear(4n, 31, G.Board{31,31,31,31,31,31,31,31,31,31}, 0n, False{}))) == 0 : U32}
def insufficient_fuel():
  {==}
BEND
cat > "$scratch/bag-repeat.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Rules/History.bend as H
law repeated_bag_piece:
  H.Epoch(127, [H.BagDraw{G.O{}, 126}, H.BagDraw{G.O{}, 126}], 126)
def repeated_bag_piece():
  ({==}, {==}, ({==}, {==}, {==}))
BEND
for name in false open unsafe fuel bag-repeat; do
    if python3 "$PROJECT_DIR/scripts/check.py" "$scratch/$name.bend" --check-only > "$scratch/$name.log" 2>&1; then
        echo "ERROR: checker accepted negative control $name ($scratch)." >&2
        exit 1
    fi
    if ! grep -q 'SOME PROOFS FAIL' "$scratch/$name.log"; then
        cat "$scratch/$name.log" >&2
        echo "ERROR: $name failed without a proof rejection ($scratch)." >&2
        exit 1
    fi
    if [ "$name" = fuel ] && ! grep -q 'Location: insufficient_fuel' "$scratch/$name.log"; then
        cat "$scratch/$name.log" >&2
        echo "ERROR: insufficient-fuel control did not reach its intended false claim." >&2
        exit 1
    fi
    if [ "$name" = bag-repeat ] && ! grep -q 'Location: repeated_bag_piece' "$scratch/$name.log"; then
        cat "$scratch/$name.log" >&2
        echo "ERROR: repeated-piece control did not reach its intended false claim." >&2
        exit 1
    fi
    echo "Rejected negative control: $name"
done
