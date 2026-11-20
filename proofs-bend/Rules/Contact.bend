import Base
import ../Tetris/Game.bend as G
import ./Cells.bend as C

# At a limiting active column, moving one bit lower either clips a floor cell
# or collides with the highest old cell. The second branch supplies that cell.
def Column(+old: U32, +packed: U32, +shift: Nat) -> Data:
  Either<&2, &2,
    Sigma<&2, &2, {G.height(old) == 0n : Nat}, _ =>
      {1n+C.column_count(U32.shrn(G.packed_cells(packed), 1n+shift)) == C.column_count(U32.shrn(G.packed_cells(packed), shift)) : Nat}>,
    {C.cell(U32.and(old, U32.shrn(G.packed_cells(packed), 1n+shift)), Nat.sub(G.height(old), 1n)) == True{} : Bool}>

def Limiting(+window: G.Window4, +shape: G.Shape, +shift: Nat) -> Data:
  G.Window4{a, b, c, d} = window
  G.Shape{p, q, r, s, width} = shape
  Either<&2, &2, {shift == G.distance(p, a) : Nat},
    Either<&2, &2, {shift == G.distance(q, b) : Nat},
      Either<&2, &2, {shift == G.distance(r, c) : Nat}, {shift == G.distance(s, d) : Nat}>>>

def DropStop(+window: G.Window4, +shape: G.Shape, +shift: Nat) -> Data:
  G.Window4{a, b, c, d} = window
  G.Shape{p, q, r, s, width} = shape
  Either<&2, &2, Column(a, p, shift),
    Either<&2, &2, Column(b, q, shift),
      Either<&2, &2, Column(c, r, shift), Column(d, s, shift)>>>
