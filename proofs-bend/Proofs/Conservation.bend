import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/State.bend as R
import ../Tetris/Placement.bend as P
import ./Clearing.bend as Clearing
import ./FullClear.bend as FullClear
import ./Addition.bend as Addition
import ./Budget.bend as Budget

def finish_if(+before: G.Board, +board: G.Board, remaining: U32, +count: Nat, lost: Bool,
  balance: {Nat.add(C.total(board), Nat.mul(count, 10n)) == Nat.add(C.total(before), 4n) : Nat}) ->
  R.PlayBalance(before, G.finish_if(board, remaining, count, lost)):
  match lost:
    case True{}: Unit{}
    case False{}: balance

def balance(+before: G.Board, +placed: G.Board, +board: G.Board, +mask: U32, +count: Nat,
  counted: {count == C.column_count(mask) : Nat},
  removed: {Nat.add(C.total(board), Nat.mul(C.column_count(mask), 10n)) == C.total(placed) : Nat},
  added: {C.total(placed) == Nat.add(C.total(before), 4n) : Nat}) ->
  {Nat.add(C.total(board), Nat.mul(count, 10n)) == Nat.add(C.total(before), 4n) : Nat}:
  %Equal.sym(Nat, count, C.column_count(mask), counted) :
    {Nat.add(C.total(board), Nat.mul(_, 10n)) == Nat.add(C.total(before), 4n) : Nat}
  Equal.trans(Nat, Nat.add(C.total(board), Nat.mul(C.column_count(mask), 10n)), C.total(placed), Nat.add(C.total(before), 4n), removed, added)

def finish(+before: G.Board, +placed: G.Board, +mask: U32, remaining: U32, cleared: G.Board & Nat,
  complete: FullClear.Complete(placed, mask, 0n, cleared),
  added: {C.total(placed) == Nat.add(C.total(before), 4n) : Nat}) -> R.PlayBalance(before, G.finish(remaining, cleared)):
  match cleared:
    case (+board, +count):
      (clean, same, counted, removed) = complete
      finish_if(before, board, remaining, count, G.is_lost(board), balance(before, placed, board, mask, count, counted, removed, added))

def play_if(+before: G.Board, remaining: U32, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, allowed: Bool,
  normalized: {G.full_rows(before) == 0 : U32}, live: {G.is_lost(before) == False{} : Bool},
  aligned: {Nat.is_le(column, Nat.sub(10n, P.shape_width(G.shape(piece, rotation)))) == allowed : Bool}) ->
  R.PlayBalance(before, G.play_if(before, remaining, G.shape(piece, rotation), column, allowed)):
  match allowed:
    case False{}: Unit{}
    case True{}:
      +shape = G.shape(piece, rotation)
      +placed = G.merge(before, shape, column)
      +mask = G.full_rows(placed)
      finish(before, placed, mask, remaining, G.clear(4n, mask, placed, 0n, U32.is_zero(mask)),
        Budget.clear_exact(before, shape, column, normalized), Addition.added_four(before, piece, rotation, column, live, aligned))

def shape_bridge(+before: G.Board, +remaining: U32, +shape: G.Shape, +column: Nat) ->
  {G.play_shape(before, remaining, shape, column) ==
    G.play_if(before, remaining, shape, column, Nat.is_le(column, Nat.sub(10n, P.shape_width(shape)))) : G.Outcome}:
  match shape:
    case G.Shape{a, b, c, d, width}: {==}

def play(+turn: G.Turn, +rotation: G.Rotation, +column: Nat, valid: R.BoardValid(R.turn_board(turn))) ->
  R.PlayBalance(R.turn_board(turn), G.play(turn, rotation, column)):
  match turn:
    case G.Turn{+board, +remaining, +piece}:
      (normalized, live) = valid
      %Equal.sym(G.Outcome, G.play_shape(board, remaining, G.shape(piece, rotation), column),
        G.play_if(board, remaining, G.shape(piece, rotation), column, Nat.is_le(column, Nat.sub(10n, P.shape_width(G.shape(piece, rotation))))),
        shape_bridge(board, remaining, G.shape(piece, rotation), column)) : R.PlayBalance(board, _)
      play_if(board, remaining, piece, rotation, column, Nat.is_le(column, Nat.sub(10n, P.shape_width(G.shape(piece, rotation)))), normalized, live, {==})
