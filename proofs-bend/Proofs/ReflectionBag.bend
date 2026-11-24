import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Reflection.bend as Reflection
import ./Bits.bend as Bits

def swap_or(a: Bool, b: Bool, rest: Bool) ->
  {Bool.or(a, Bool.or(b, rest)) == Bool.or(b, Bool.or(a, rest)) : Bool}:
  match a b:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def zero_choice(b: Bool) ->
  {Cmp.is_eq(Bool.pick(Cmp, b, GT{}, EQ{})) == Bool.not(b) : Bool}:
  match b:
    case False{}: {==}
    case True{}: {==}

def zero_view(+value: Word(32n)) ->
  {U32.is_zero(U32{value}) == Bool.not(Bits.nonzero(32n, value)) : Bool}:
  %Equal.sym(Cmp, Word.cmp(32n, value, Word.zero(32n)),
    Bool.pick(Cmp, Bits.nonzero(32n, value), GT{}, EQ{}), Bits.cmp_zero(32n, value)) :
    {Cmp.is_eq(_) == Bool.not(Bits.nonzero(32n, value)) : Bool}
  zero_choice(Bits.nonzero(32n, value))

def same_nonzero(+o: Bool, +i: Bool, +s: Bool, +z: Bool, +t: Bool, +l: Bool, +j: Bool, +rest: Bool) ->
  {Bool.or(o, Bool.or(i, Bool.or(s, Bool.or(z, Bool.or(t, Bool.or(l, Bool.or(j, rest))))))) ==
   Bool.or(o, Bool.or(i, Bool.or(z, Bool.or(s, Bool.or(t, Bool.or(j, Bool.or(l, rest))))))) : Bool}:
  %swap_or(l, j, rest) :
    {Bool.or(o, Bool.or(i, Bool.or(s, Bool.or(z, Bool.or(t, Bool.or(l, Bool.or(j, rest))))))) ==
     Bool.or(o, Bool.or(i, Bool.or(z, Bool.or(s, Bool.or(t, _))))) : Bool}
  %swap_or(s, z, Bool.or(t, Bool.or(l, Bool.or(j, rest)))) :
    {Bool.or(o, Bool.or(i, Bool.or(s, Bool.or(z, Bool.or(t, Bool.or(l, Bool.or(j, rest))))))) ==
     Bool.or(o, Bool.or(i, _)) : Bool}
  {==}

def same_zero(+value: U32) ->
  {U32.is_zero(value) == U32.is_zero(Reflection.mask(value)) : Bool}:
  match value:
    case U32{WCon{+o, WCon{+i, WCon{+s, WCon{+z, WCon{+t, WCon{+l, WCon{+j, +rest}}}}}}}}:
      +left : Word(32n) = WCon{o, WCon{i, WCon{s, WCon{z, WCon{t, WCon{l, WCon{j, rest}}}}}}}
      +right : Word(32n) = WCon{o, WCon{i, WCon{z, WCon{s, WCon{t, WCon{j, WCon{l, rest}}}}}}}
      %Equal.sym(Bool, U32.is_zero(U32{left}), Bool.not(Bits.nonzero(32n, left)), zero_view(left)) :
        {_ == U32.is_zero(U32{right}) : Bool}
      %Equal.sym(Bool, U32.is_zero(U32{right}), Bool.not(Bits.nonzero(32n, right)), zero_view(right)) :
        {Bool.not(Bits.nonzero(32n, left)) == _ : Bool}
      Equal.cong(Bool, Bool, b => Bool.not(b), Bits.nonzero(32n, left), Bits.nonzero(32n, right),
        same_nonzero(o, i, s, z, t, l, j, Bits.nonzero(25n, rest)))

def selected(+value: U32, +piece: Game.Piece) ->
  {Reflection.mask(U32.and(value, Game.piece_mask(piece))) ==
   U32.and(Reflection.mask(value), Game.piece_mask(Reflection.piece(piece))) : U32}:
  match value:
    case U32{WCon{o, WCon{i, WCon{s, WCon{z, WCon{t, WCon{l, WCon{j, rest}}}}}}}}:
      match piece:
        case Game.O{}: {==}
        case Game.I{}: {==}
        case Game.S{}: {==}
        case Game.Z{}: {==}
        case Game.T{}: {==}
        case Game.L{}: {==}
        case Game.J{}: {==}

def consumed(+value: U32, +piece: Game.Piece) ->
  {Reflection.mask(U32.and(value, U32.not(Game.piece_mask(piece)))) ==
   U32.and(Reflection.mask(value), U32.not(Game.piece_mask(Reflection.piece(piece)))) : U32}:
  match value:
    case U32{WCon{o, WCon{i, WCon{s, WCon{z, WCon{t, WCon{l, WCon{j, rest}}}}}}}}:
      match piece:
        case Game.O{}: {==}
        case Game.I{}: {==}
        case Game.S{}: {==}
        case Game.Z{}: {==}
        case Game.T{}: {==}
        case Game.L{}: {==}
        case Game.J{}: {==}

def refill_flag(value: U32, zero: Bool) ->
  {Reflection.mask(Game.refill(value, zero)) == Game.refill(Reflection.mask(value), zero) : U32}:
  match zero:
    case False{}: {==}
    case True{}: {==}

def refill(+value: U32) ->
  {Reflection.mask(Game.refill(value, U32.is_zero(value))) ==
   Game.refill(Reflection.mask(value), U32.is_zero(Reflection.mask(value))) : U32}:
  %same_zero(value) :
    {Reflection.mask(Game.refill(value, U32.is_zero(value))) == Game.refill(Reflection.mask(value), _) : U32}
  refill_flag(value, U32.is_zero(value))

def available(+value: U32, +piece: Game.Piece) ->
  {Game.available(value, piece) == Game.available(Reflection.mask(value), Reflection.piece(piece)) : Bool}:
  +ready = Game.refill(value, U32.is_zero(value))
  +original = U32.and(ready, Game.piece_mask(piece))
  %refill(value) :
    {U32.is_ne(original, 0) == U32.is_ne(U32.and(_, Game.piece_mask(Reflection.piece(piece))), 0) : Bool}
  %selected(ready, piece) :
    {U32.is_ne(original, 0) == U32.is_ne(_, 0) : Bool}
  %same_zero(original) :
    {Bool.not(U32.is_zero(original)) == Bool.not(_) : Bool}
  {==}

def draw_if(+board: Game.Board, +value: U32, +piece: Game.Piece, allowed: Bool) ->
  {Reflection.drawn(Game.draw_if(board, value, piece, allowed)) ==
   Game.draw_if(Reflection.board(board), Reflection.mask(value), Reflection.piece(piece), allowed) : Maybe<&2, Game.Turn>}:
  match allowed:
    case False{}: {==}
    case True{}:
      %consumed(value, piece) :
        {Some{Game.Turn{Reflection.board(board), Reflection.mask(U32.and(value, U32.not(Game.piece_mask(piece)))),
           Reflection.piece(piece)}} == Some{Game.Turn{Reflection.board(board), _, Reflection.piece(piece)}} : Maybe<&2, Game.Turn>}
      {==}

def draw(+state: Game.State, +piece: Game.Piece) ->
  {Reflection.drawn(Game.draw(state, piece)) ==
   Game.draw(Reflection.state(state), Reflection.piece(piece)) : Maybe<&2, Game.Turn>}:
  match state:
    case Game.State{+board, +value}:
      +ready = Game.refill(value, U32.is_zero(value))
      +other = Reflection.piece(piece)
      %refill(value) :
        {Reflection.drawn(Game.draw_if(board, ready, piece, Game.available(ready, piece))) ==
         Game.draw_if(Reflection.board(board), _, other, Game.available(_, other)) : Maybe<&2, Game.Turn>}
      %available(ready, piece) :
        {Reflection.drawn(Game.draw_if(board, ready, piece, Game.available(ready, piece))) ==
         Game.draw_if(Reflection.board(board), Reflection.mask(ready), other, _) : Maybe<&2, Game.Turn>}
      draw_if(board, ready, piece, Game.available(ready, piece))

def mask_involution(value: U32) -> {Reflection.mask(Reflection.mask(value)) == value : U32}:
  match value:
    case U32{WCon{o, WCon{i, WCon{s, WCon{z, WCon{t, WCon{l, WCon{j, rest}}}}}}}}: {==}

def piece_involution(value: Game.Piece) -> {Reflection.piece(Reflection.piece(value)) == value : Game.Piece}:
  match value:
    case Game.O{}: {==}
    case Game.I{}: {==}
    case Game.S{}: {==}
    case Game.Z{}: {==}
    case Game.T{}: {==}
    case Game.L{}: {==}
    case Game.J{}: {==}
