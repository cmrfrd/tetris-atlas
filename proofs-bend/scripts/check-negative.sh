#!/bin/sh
# Small Bend-only controls for false and unsafe claims.
set -eu
. "$(dirname -- "$0")/common.sh"
scratch=$(mktemp -d "$REPO_DIR/artifacts/bend-negative.XXXXXX")
trap 'rm -rf "$scratch"' EXIT HUP INT TERM

cat > "$scratch/false.bend" <<'BEND'
import Base
law false_equality:
  {0n == 1n : Nat}
def false_equality():
  {==}
BEND
cat > "$scratch/unsafe.bend" <<'BEND'
import Base
@unsafe def loop(n: Nat) -> Nat:
  loop(n)
law unsafe_proof:
  {0n == 0n : Nat}
def unsafe_proof():
  {==}
BEND
# A width certificate whose O placement from the empty board (bag {O})
# names the empty end board instead of the board it reaches.
cat > "$scratch/width.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Policy.bend as P
import ../../proofs-bend/Tetris/WidthCert.bend as W
def arm() -> W.Arm:
  W.Arm{P.AtlasMove{G.R0{}, 0n}, 0}
def node(board: G.Board) -> W.Node:
  W.Node{board, arm(), arm(), arm(), arm(), arm(), arm(), arm()}
law wrong_landing:
  {W.check(~(board => True{}), W.Split{W.Leaf{0, W.Tip{node(G.empty())}}, W.Leaf{1, W.Tip{node(G.empty())}}}) == True{} : Bool}
def wrong_landing():
  {==}
BEND

for name in false unsafe width; do
    if "$PROJECT_DIR/scripts/check.sh" "$scratch/$name.bend" > "$scratch/$name.log" 2>&1; then
        echo "negative control accepted: $name" >&2
        exit 1
    fi
    if ! grep -Fxq 'SOME PROOFS FAIL' "$scratch/$name.log"; then
        echo "negative control lacked proof failure verdict: $name" >&2
        cat "$scratch/$name.log" >&2
        exit 1
    fi
    echo "Rejected Bend negative control: $name"
done
