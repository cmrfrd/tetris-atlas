import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ./Bits.bend as B

def above_or(+a: U32, +b: U32) ->
  {R.above(U32.or(a, b)) == Bool.or(R.above(a), R.above(b)) : Bool}:
  %Equal.sym(U32, U32.shrn(U32.or(a, b), 20n), U32.or(U32.shrn(a, 20n), U32.shrn(b, 20n)), B.u32_shrn_or(20n, a, b)) :
    {U32.is_ne(_, 0) == Bool.or(R.above(a), R.above(b)) : Bool}
  B.u32_nonzero_or(U32.shrn(a, 20n), U32.shrn(b, 20n))

def chain(+columns: +List<U32>, +acc: U32) ->
  {R.above(R.or_fold(columns, acc)) == R.above_fold(columns, R.above(acc)) : Bool}:
  match columns:
    case Nil{}: {==}
    case Con{head, tail}:
      Equal.trans(Bool,
        R.above(R.or_fold(tail, U32.or(acc, head))),
        R.above_fold(tail, R.above(U32.or(acc, head))),
        R.above_fold(tail, Bool.or(R.above(acc), R.above(head))),
        chain(tail, U32.or(acc, head)),
        Equal.cong(Bool, Bool, flag => R.above_fold(tail, flag),
          R.above(U32.or(acc, head)), Bool.or(R.above(acc), R.above(head)), above_or(acc, head)))

def ceiling(board: G.Board) -> {G.is_lost(board) == R.overflow(board) : Bool}:
  match board:
    case G.Board{a, b, c, d, e, f, g, h, i, j}:
      chain([b, c, d, e, f, g, h, i, j], a)
