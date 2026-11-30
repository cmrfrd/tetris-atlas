import Base
import ../Tetris/Game.bend as G
import ../Tetris/Placement.bend as P
import ../Tetris/State.bend as State
import ../Tetris/Solid.bend as S
import ../Tetris/Potential.bend as Potential
import ./PotentialLanding.bend as Landing
import ./FloorBarrier.bend as FloorBarrier
import ./Solid.bend as Solid
import ./FullClear.bend as FullClear
import ./Bits.bend as Bits
import ./WordEquality.bend as WordEq
import ./InverseGrid.bend as InverseGrid

def overhang_zero_from_prefix(+column: U32,
  prefix: {S.column_prefix(column) == True{} : Bool}) -> {Potential.overhang(column) == 0 : U32}:
  +solid_flag = Equal.trans(Bool, S.column(column), S.column_prefix(column), True{},
    Solid.column(column), prefix)
  FullClear.zero_true(Potential.overhang(column), solid_flag)

def prefix_from_overhang_zero(+column: U32,
  zero: {Potential.overhang(column) == 0 : U32}) -> {S.column_prefix(column) == True{} : Bool}:
  +solid_flag = Equal.cong(U32, Bool, U32.is_zero, Potential.overhang(column), 0, zero)
  Equal.trans(Bool, S.column_prefix(column), S.column(column), True{},
    Equal.sym(Bool, S.column(column), S.column_prefix(column), Solid.column(column)), solid_flag)

def u32_and_not_zero(+word: U32) -> {U32.and(word, U32.not(0)) == word : U32}:
  match word:
    case U32{bits}:
      WordEq.u32(Word.and(32n, bits, Word.not(32n, Word.zero(32n))), bits,
        Bits.and_ones(32n, bits))

def column_order_parent_solid(+old: U32, +sprite: U32,
  order: Landing.ColumnOrder(old, sprite),
  union_solid: {S.column_prefix(U32.or(old, sprite)) == True{} : Bool}) ->
  {S.column_prefix(old) == True{} : Bool}:
  +union_overhang_zero = overhang_zero_from_prefix(U32.or(old, sprite), union_solid)
  +not_eq = Equal.cong(U32, U32, U32.not, Potential.overhang(U32.or(old, sprite)), 0,
    union_overhang_zero)
  +and_eq = Equal.cong(U32, U32, mask => U32.and(Potential.overhang(old), mask),
    U32.not(Potential.overhang(U32.or(old, sprite))), U32.not(0), not_eq)
  +old_and_not_zero_eq_zero = Equal.trans(U32,
    U32.and(Potential.overhang(old), U32.not(0)),
    U32.and(Potential.overhang(old), U32.not(Potential.overhang(U32.or(old, sprite)))), 0,
    Equal.sym(U32,
      U32.and(Potential.overhang(old), U32.not(Potential.overhang(U32.or(old, sprite)))),
      U32.and(Potential.overhang(old), U32.not(0)), and_eq), order)
  +old_overhang_zero = Equal.trans(U32, Potential.overhang(old),
    U32.and(Potential.overhang(old), U32.not(0)), 0,
    Equal.sym(U32, U32.and(Potential.overhang(old), U32.not(0)), Potential.overhang(old),
      u32_and_not_zero(Potential.overhang(old))), old_and_not_zero_eq_zero)
  prefix_from_overhang_zero(old, old_overhang_zero)

def successful_zero_clear_solid_column_predecessor(+parent: G.State, +piece: G.Piece,
  +rotation: G.Rotation, +column: Nat, +next: G.State, +index: Nat,
  live: {G.is_lost(State.state_board(parent)) == False{} : Bool},
  normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, 0n} : G.Outcome},
  child_solid: {S.column_prefix(FloorBarrier.at(State.state_board(next), index)) == True{} : Bool}) ->
  {S.column_prefix(FloorBarrier.at(State.state_board(parent), index)) == True{} : Bool}:
  +board = State.state_board(parent)
  +shape = G.shape(piece, rotation)
  +sprite = P.sprite(board, shape, column)
  +child_union = InverseGrid.successful_zero_clear_union(parent, piece, rotation, column, next,
    normalized, accepted)
  +child_column_eq = Equal.cong(G.Board, U32, value => FloorBarrier.at(value, index),
    State.state_board(next), P.or_board(board, sprite), child_union)
  +union_column_eq = Equal.trans(U32, U32.or(FloorBarrier.at(board, index), FloorBarrier.at(sprite, index)),
    FloorBarrier.at(P.or_board(board, sprite), index), FloorBarrier.at(State.state_board(next), index),
    Equal.sym(U32, FloorBarrier.at(P.or_board(board, sprite), index),
      U32.or(FloorBarrier.at(board, index), FloorBarrier.at(sprite, index)),
      FloorBarrier.at_or(board, sprite, index)),
    Equal.sym(U32, FloorBarrier.at(State.state_board(next), index),
      FloorBarrier.at(P.or_board(board, sprite), index), child_column_eq))
  +union_prefix_eq = Equal.cong(U32, Bool, S.column_prefix,
    U32.or(FloorBarrier.at(board, index), FloorBarrier.at(sprite, index)),
    FloorBarrier.at(State.state_board(next), index), union_column_eq)
  +union_solid = Equal.trans(Bool,
    S.column_prefix(U32.or(FloorBarrier.at(board, index), FloorBarrier.at(sprite, index))),
    S.column_prefix(FloorBarrier.at(State.state_board(next), index)), True{}, union_prefix_eq, child_solid)
  column_order_parent_solid(FloorBarrier.at(board, index), FloorBarrier.at(sprite, index),
    FloorBarrier.at_order(board, sprite, index, Landing.actual(board, piece, rotation, column, live)), union_solid)
