import Base
import ../Tetris/Game.bend as Game
import ../Rules/Reflection.bend as Reflection
import ./Bits.bend as Bits
import ./WordEquality.bend as WordEquality

def board_involution(value: Game.Board) ->
  {Reflection.board(Reflection.board(value)) == value : Game.Board}:
  match value:
    case Game.Board{a, b, c, d, e, f, g, h, i, j}: {==}

def collapse(value: Game.Board, keep: U32) ->
  {Reflection.board(Game.collapse(value, keep)) == Game.collapse(Reflection.board(value), keep) : Game.Board}:
  match value:
    case Game.Board{a, b, c, d, e, f, g, h, i, j}: {==}

def clear(+fuel: Nat, +mask: U32, +value: Game.Board, +count: Nat, +done: Bool) ->
  {Reflection.cleared(Game.clear(fuel, mask, value, count, done))
    == Game.clear(fuel, mask, Reflection.board(value), count, done) : Game.Board & Nat}:
  match fuel done:
    case 0n _: {==}
    case 1n+rest True{}: {==}
    case 1n+rest False{}:
      +keep = U32.sub(U32.shln(1, U32.ctz(mask)), 1)
      +next = Game.collapse_col(mask, keep)
      %collapse(value, keep) :
        {Reflection.cleared(Game.clear(rest, next, Game.collapse(value, keep), 1n+count, U32.is_zero(next)))
          == Game.clear(rest, next, _, 1n+count, U32.is_zero(next)) : Game.Board & Nat}
      clear(rest, next, Game.collapse(value, keep), 1n+count, U32.is_zero(next))

def shape(+piece: Game.Piece, +rotation: Game.Rotation) ->
  {Reflection.shape(Game.shape(piece, rotation))
    == Game.shape(Reflection.piece(piece), Reflection.rotation(piece, rotation)) : Game.Shape}:
  match piece rotation:
    case Game.O{} Game.R0{}: {==}
    case Game.O{} Game.R90{}: {==}
    case Game.O{} Game.R180{}: {==}
    case Game.O{} Game.R270{}: {==}
    case Game.I{} Game.R0{}: {==}
    case Game.I{} Game.R90{}: {==}
    case Game.I{} Game.R180{}: {==}
    case Game.I{} Game.R270{}: {==}
    case Game.S{} Game.R0{}: {==}
    case Game.S{} Game.R90{}: {==}
    case Game.S{} Game.R180{}: {==}
    case Game.S{} Game.R270{}: {==}
    case Game.Z{} Game.R0{}: {==}
    case Game.Z{} Game.R90{}: {==}
    case Game.Z{} Game.R180{}: {==}
    case Game.Z{} Game.R270{}: {==}
    case Game.T{} Game.R0{}: {==}
    case Game.T{} Game.R90{}: {==}
    case Game.T{} Game.R180{}: {==}
    case Game.T{} Game.R270{}: {==}
    case Game.L{} Game.R0{}: {==}
    case Game.L{} Game.R90{}: {==}
    case Game.L{} Game.R180{}: {==}
    case Game.L{} Game.R270{}: {==}
    case Game.J{} Game.R0{}: {==}
    case Game.J{} Game.R90{}: {==}
    case Game.J{} Game.R180{}: {==}
    case Game.J{} Game.R270{}: {==}


def and_comm(+n: Nat, +a: Word(n), +b: Word(n)) ->
  {Word.and(n, a, b) == Word.and(n, b, a) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+rest:
      match a b:
        case WCon{False{}, at} WCon{False{}, bt}:
          WordEquality.cons(rest, False{}, Word.and(rest, at, bt), Word.and(rest, bt, at), and_comm(rest, at, bt))
        case WCon{False{}, at} WCon{True{}, bt}:
          WordEquality.cons(rest, False{}, Word.and(rest, at, bt), Word.and(rest, bt, at), and_comm(rest, at, bt))
        case WCon{True{}, at} WCon{False{}, bt}:
          WordEquality.cons(rest, False{}, Word.and(rest, at, bt), Word.and(rest, bt, at), and_comm(rest, at, bt))
        case WCon{True{}, at} WCon{True{}, bt}:
          WordEquality.cons(rest, True{}, Word.and(rest, at, bt), Word.and(rest, bt, at), and_comm(rest, at, bt))

def u32_and_comm(+a: U32, +b: U32) -> {U32.and(a, b) == U32.and(b, a) : U32}:
  match a b:
    case U32{aw} U32{bw}:
      WordEquality.u32(Word.and(32n, aw, bw), Word.and(32n, bw, aw), and_comm(32n, aw, bw))

def fold_and(columns: +List<U32>, acc: U32) -> U32:
  match columns:
    case Nil{}: acc
    case Con{first, rest}: fold_and(rest, U32.and(acc, first))

def fold_and_reverse(columns: +List<U32>, first: U32) -> U32:
  match columns:
    case Nil{}: first
    case Con{second, rest}: U32.and(fold_and_reverse(rest, second), first)

def move_factor(+columns: +List<U32>, +a: U32, +b: U32) ->
  {fold_and(columns, U32.and(a, b)) == U32.and(fold_and(columns, b), a) : U32}:
  match columns:
    case Nil{}: u32_and_comm(a, b)
    case Con{+first, +rest}:
      %Equal.sym(U32, U32.and(U32.and(a, b), first), U32.and(a, U32.and(b, first)),
                 Bits.u32_and_assoc(a, b, first)) :
        {fold_and(rest, _) == U32.and(fold_and(rest, U32.and(b, first)), a) : U32}
      move_factor(rest, a, U32.and(b, first))

def same_fold(+columns: +List<U32>, +first: U32) ->
  {fold_and(columns, first) == fold_and_reverse(columns, first) : U32}:
  match columns:
    case Nil{}: {==}
    case Con{+second, +rest}:
      %Equal.sym(U32, fold_and(rest, U32.and(first, second)), U32.and(fold_and(rest, second), first),
                 move_factor(rest, first, second)) :
        {_ == U32.and(fold_and_reverse(rest, second), first) : U32}
      %Equal.sym(U32, fold_and(rest, second), fold_and_reverse(rest, second), same_fold(rest, second)) :
        {U32.and(_, first) == U32.and(fold_and_reverse(rest, second), first) : U32}
      {==}

def full_rows(value: Game.Board) ->
  {Game.full_rows(value) == Game.full_rows(Reflection.board(value)) : U32}:
  match value:
    case Game.Board{a, b, c, d, e, f, g, h, i, j}:
      same_fold(Con{b, Con{c, Con{d, Con{e, Con{f, Con{g, Con{h, Con{i, Con{j, Nil{}}}}}}}}}}, a)

def clear_full(+fuel: Nat, +value: Game.Board) ->
  {Reflection.cleared(Game.clear(fuel, Game.full_rows(value), value, 0n, U32.is_zero(Game.full_rows(value))))
    == Game.clear(fuel, Game.full_rows(Reflection.board(value)), Reflection.board(value), 0n,
                  U32.is_zero(Game.full_rows(Reflection.board(value)))) : Game.Board & Nat}:
  %full_rows(value) :
    {Reflection.cleared(Game.clear(fuel, Game.full_rows(value), value, 0n, U32.is_zero(Game.full_rows(value))))
      == Game.clear(fuel, _, Reflection.board(value), 0n, U32.is_zero(_)) : Game.Board & Nat}
  clear(fuel, Game.full_rows(value), value, 0n, U32.is_zero(Game.full_rows(value)))
