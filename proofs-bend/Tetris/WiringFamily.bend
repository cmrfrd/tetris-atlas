import Base
import ./Game.bend as G
import ./BoardSet.bend as Boards

# The boards of the Wiring family, as literal board sets, written by
# scripts/gen-family-proof.py from family.txt: 13 boards in 1 layer(s).
# A handoff may land on a listed board or on its mirror image.
# Layer 0 is `first()` with the empty board inserted; layer k > 0 is `layer<k>()`.
# These are chosen boards, not a cap: no height or hole limit is stated.

def first() -> Boards.BoardSet:
  Boards.Fork{
    Boards.Fork{
      Boards.Bucket{[G.Board{7, 6, 15, 6, 3, 1, 7, 7, 7, 7}]},
      Boards.Fork{
        Boards.Fork{
          Boards.Fork{
            Boards.Bucket{[G.Board{6, 15, 3, 6, 7, 1, 7, 7, 7, 7}]},
            Boards.Bucket{[G.Board{6, 15, 3, 6, 7, 7, 7, 7, 1, 7}]}},
          Boards.Vacant{}},
        Boards.Fork{
          Boards.Fork{
            Boards.Bucket{[G.Board{3, 6, 15, 6, 7, 1, 7, 7, 7, 7}]},
            Boards.Bucket{[G.Board{3, 6, 15, 6, 7, 7, 7, 7, 1, 7}]}},
          Boards.Vacant{}}}},
    Boards.Fork{
      Boards.Fork{
        Boards.Vacant{},
        Boards.Fork{
          Boards.Fork{
            Boards.Bucket{[G.Board{6, 15, 15, 6, 1, 7, 7, 7, 1, 7}]},
            Boards.Fork{
              Boards.Bucket{[G.Board{6, 15, 15, 6, 1, 1, 7, 7, 7, 7}]},
              Boards.Bucket{[G.Board{7, 6, 15, 6, 3, 7, 7, 7, 1, 7}]}}},
          Boards.Fork{
            Boards.Bucket{[G.Board{7, 6, 3, 6, 15, 7, 7, 7, 1, 7}]},
            Boards.Bucket{[G.Board{7, 6, 3, 6, 15, 1, 7, 7, 7, 7}]}}}},
      Boards.Fork{
        Boards.Bucket{[G.Board{15, 6, 7, 2, 1, 1, 1, 1, 7, 1}]},
        Boards.Bucket{[G.Board{6, 15, 7, 2, 1, 1, 1, 1, 7, 1}]}}}}

# The roots: the boards whose handoff Proofs/WiringFamily.bend proves.
def roots() -> Boards.BoardSet:
  Boards.Fork{
    Boards.Bucket{[G.Board{0, 0, 0, 0, 0, 0, 0, 0, 0, 0}]},
    Boards.Fork{
      Boards.Vacant{},
      Boards.Fork{
        Boards.Bucket{[G.Board{15, 6, 7, 2, 1, 1, 1, 1, 7, 1}]},
        Boards.Bucket{[G.Board{6, 15, 7, 2, 1, 1, 1, 1, 7, 1}]}}}}
