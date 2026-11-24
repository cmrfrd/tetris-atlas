import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ../Tetris/Cells.bend as C

def Complete(+original: G.Board, +mask: U32, +offset: Nat, cleared: G.Board & Nat) -> Type:
  (board, count) = cleared
  {G.full_rows(board) == 0 : U32} &
  {board == C.filter_board(original, mask) : G.Board} &
  {count == Nat.add(offset, C.column_count(mask)) : Nat} &
  {Nat.add(C.total(board), Nat.mul(C.column_count(mask), 10n)) == C.total(original) : Nat}

def no_full_clear(+board: G.Board, no_full: {G.full_rows(board) == 0 : U32}) ->
  {G.clear(4n, G.full_rows(board), board, 0n, U32.is_zero(G.full_rows(board))) == (board, 0n) : G.Board & Nat}:
  %Equal.sym(U32, G.full_rows(board), 0, no_full) :
    {G.clear(4n, _, board, 0n, U32.is_zero(_)) == (board, 0n) : G.Board & Nat}
  {==}

def le_add(n: Nat, k: Nat) -> {Nat.is_le(n, Nat.add(n, k)) == True{} : Bool}:
  match n k:
    case 0n 0n: {==}
    case 0n 1n+p: {==}
    case 1n+p 0n: le_add(p, 0n)
    case 1n+p 1n+q: le_add(p, 1n+q)

def add_succ(n: Nat, -k: Nat) -> {1n+Nat.add(n, k) == Nat.add(n, 1n+k) : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      %add_succ(p, k) : {2n+Nat.add(p, k) == 1n+_ : Nat}
      {==}

def clear_bound(fuel: Nat, +mask: U32, board: G.Board, +count: Nat, done: Bool) ->
  {Nat.is_le(R.lines(G.clear(fuel, mask, board, count, done)), Nat.add(count, fuel)) == True{} : Bool}:
  match fuel done:
    case 0n _: le_add(count, 0n)
    case 1n+p True{}: le_add(count, 1n+p)
    case 1n+p False{}:
      +keep = U32.sub(U32.shln(1, U32.ctz(mask)), 1)
      +next = G.collapse_col(mask, keep)
      %add_succ(count, p) :
        {Nat.is_le(R.lines(G.clear(1n+p, mask, board, count, False{})), _) == True{} : Bool}
      clear_bound(p, next, G.collapse(board, keep), 1n+count, U32.is_zero(next))

def finish_if_bound(board: G.Board, remaining: U32, count: Nat, lost: Bool,
  bound: {Nat.is_le(count, 4n) == True{} : Bool}) ->
  R.LinesBound(G.finish_if(board, remaining, count, lost)):
  match lost:
    case True{}: Unit{}
    case False{}: bound

def finish_bound(remaining: U32, cleared: G.Board & Nat,
  bound: {Nat.is_le(R.lines(cleared), 4n) == True{} : Bool}) ->
  R.LinesBound(G.finish(remaining, cleared)):
  match cleared:
    case (+board, count): finish_if_bound(board, remaining, count, G.is_lost(board), bound)

def play_if_bound(+board: G.Board, remaining: U32, +shape: G.Shape, +column: Nat, valid: Bool) ->
  R.LinesBound(G.play_if(board, remaining, shape, column, valid)):
  match valid:
    case False{}: Unit{}
    case True{}:
      +placed = G.merge(board, shape, column)
      +mask = G.full_rows(placed)
      finish_bound(remaining, G.clear(4n, mask, placed, 0n, U32.is_zero(mask)),
        clear_bound(4n, mask, placed, 0n, U32.is_zero(mask)))

def play_shape_bound(board: G.Board, remaining: U32, shape: G.Shape, +column: Nat) ->
  R.LinesBound(G.play_shape(board, remaining, shape, column)):
  match shape:
    case G.Shape{+a, +b, +c, +d, +width}:
      play_if_bound(board, remaining, G.Shape{a, b, c, d, width}, column,
        Nat.is_le(column, Nat.sub(10n, width)))

def play_bound(turn: G.Turn, rotation: G.Rotation, column: Nat) -> R.LinesBound(G.play(turn, rotation, column)):
  match turn:
    case G.Turn{board, remaining, current}:
      play_shape_bound(board, remaining, G.shape(current, rotation), column)
