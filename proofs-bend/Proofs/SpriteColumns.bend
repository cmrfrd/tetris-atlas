import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Placement.bend as P

def nonempty(+column: U32) -> Bool:
  Bool.not(U32.is_zero(column))

def lanes_consecutive(window: G.Window4) -> Bool:
  G.Window4{a, b, c, d} = window
  C.row_at_most_one_run([nonempty(a), nonempty(b), nonempty(c), nonempty(d)])

def columns_share_cell(+left: U32, +right: U32) -> Bool:
  Bool.not(U32.is_zero(U32.and(left, right)))

def overlap_if_both_nonempty(+left: U32, +right: U32) -> Bool:
  Bool.or(Bool.not(Bool.and(nonempty(left), nonempty(right))), columns_share_cell(left, right))

def adjacent_nonempty_columns_overlap(window: G.Window4) -> Bool:
  G.Window4{+a, +b, +c, +d} = window
  Bool.and(overlap_if_both_nonempty(a, b),
    Bool.and(overlap_if_both_nonempty(b, c), overlap_if_both_nonempty(c, d)))

def one_occupied_lane(window: G.Window4) -> Bool:
  G.Window4{a, b, c, d} = window
  Nat.is_eq(Nat.add(Nat.add(Nat.add(
    Bool.pick(Nat, nonempty(a), 1n, 0n),
    Bool.pick(Nat, nonempty(b), 1n, 0n)),
    Bool.pick(Nat, nonempty(c), 1n, 0n)),
    Bool.pick(Nat, nonempty(d), 1n, 0n)), 1n)

def is_vertical_i(+piece: G.Piece, +rotation: G.Rotation) -> Bool:
  match piece rotation:
    case G.I{} G.R90{}: True{}
    case G.I{} G.R270{}: True{}
    case _ _: False{}

def canonical_window(+piece: G.Piece, +rotation: G.Rotation) -> G.Window4:
  P.sprite_window(G.shape(piece, rotation), 0n)

def CanonicalColumnFacts(+piece: G.Piece, +rotation: G.Rotation) -> Type:
  {lanes_consecutive(canonical_window(piece, rotation)) == True{} : Bool} &
  ({adjacent_nonempty_columns_overlap(canonical_window(piece, rotation)) == True{} : Bool} &
   {one_occupied_lane(canonical_window(piece, rotation)) == is_vertical_i(piece, rotation) : Bool})

def canonical_column_facts(+piece: G.Piece, +rotation: G.Rotation) -> CanonicalColumnFacts(piece, rotation):
  match piece rotation:
    case G.O{} _: Tuple{{==}, Tuple{{==}, {==}}}
    case G.I{} G.R0{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.I{} G.R90{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.I{} G.R180{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.I{} G.R270{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.S{} G.R0{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.S{} G.R90{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.S{} G.R180{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.S{} G.R270{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.Z{} G.R0{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.Z{} G.R90{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.Z{} G.R180{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.Z{} G.R270{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.T{} G.R0{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.T{} G.R90{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.T{} G.R180{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.T{} G.R270{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.L{} G.R0{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.L{} G.R90{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.L{} G.R180{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.L{} G.R270{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.J{} G.R0{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.J{} G.R90{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.J{} G.R180{}: Tuple{{==}, Tuple{{==}, {==}}}
    case G.J{} G.R270{}: Tuple{{==}, Tuple{{==}, {==}}}
