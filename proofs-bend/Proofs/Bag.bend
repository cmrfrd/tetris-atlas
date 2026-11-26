import Base
import ../Tetris/Equality.bend as Keys
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ./Bits.bend as B

def draw_effect_if(+board: G.Board, mask: U32, +piece: G.Piece, allowed: Bool) ->
  R.DrawEffect(board, piece, G.draw_if(board, mask, piece, allowed)):
  match allowed:
    case False{}: Unit{}
    case True{}: ({==}, {==}, B.u32_cleared_zero(mask, G.piece_mask(piece)))

def draw_effect(+board: G.Board, +mask: U32, +piece: G.Piece) ->
  R.DrawEffect(board, piece, G.draw(G.State{board, mask}, piece)):
  +bag = G.refill(mask, U32.is_zero(mask))
  draw_effect_if(board, bag, piece, G.available(bag, piece))

def reject_absent(board: G.Board, +mask: U32, +piece: G.Piece,
  +nonempty: {U32.is_zero(mask) == False{} : Bool},
  absent: {U32.and(mask, G.piece_mask(piece)) == 0 : U32}) ->
  {G.draw(G.State{board, mask}, piece) == None{} : Maybe<&2, G.Turn>}:
  %Equal.sym(Bool, U32.is_zero(mask), False{}, nonempty) :
    {R.draw_flags(board, mask, piece, _) == None{} : Maybe<&2, G.Turn>}
  %Equal.sym(Bool, U32.is_zero(mask), False{}, nonempty) :
    {G.draw_if(board, mask, piece, U32.is_ne(U32.and(G.refill(mask, _), G.piece_mask(piece)), 0)) == None{} : Maybe<&2, G.Turn>}
  %Equal.sym(U32, U32.and(mask, G.piece_mask(piece)), 0, absent) :
    {G.draw_if(board, mask, piece, U32.is_ne(_, 0)) == None{} : Maybe<&2, G.Turn>}
  {==}

def accept_present(+board: G.Board, +mask: U32, +piece: G.Piece,
  +nonempty: {U32.is_zero(mask) == False{} : Bool},
  present: {U32.is_ne(U32.and(mask, G.piece_mask(piece)), 0) == True{} : Bool}) ->
  {G.draw(G.State{board, mask}, piece) == Some{G.Turn{board, U32.and(mask, U32.not(G.piece_mask(piece))), piece}} : Maybe<&2, G.Turn>}:
  %Equal.sym(Bool, U32.is_zero(mask), False{}, nonempty) :
    {R.draw_flags(board, mask, piece, _) == Some{G.Turn{board, U32.and(mask, U32.not(G.piece_mask(piece))), piece}} : Maybe<&2, G.Turn>}
  %Equal.sym(Bool, U32.is_zero(mask), False{}, nonempty) :
    {G.draw_if(board, mask, piece, U32.is_ne(U32.and(G.refill(mask, _), G.piece_mask(piece)), 0)) == Some{G.Turn{board, U32.and(mask, U32.not(G.piece_mask(piece))), piece}} : Maybe<&2, G.Turn>}
  %Equal.sym(Bool, U32.is_ne(U32.and(mask, G.piece_mask(piece)), 0), True{}, present) :
    {G.draw_if(board, mask, piece, _) == Some{G.Turn{board, U32.and(mask, U32.not(G.piece_mask(piece))), piece}} : Maybe<&2, G.Turn>}
  {==}

def impossible_other(mask: U32, piece: G.Piece, other: G.Piece, contradiction: Empty) ->
  {U32.and(U32.and(mask, U32.not(G.piece_mask(piece))), G.piece_mask(other)) == U32.and(mask, G.piece_mask(other)) : U32}:
  match contradiction:

def other_bits(+mask: U32, piece: G.Piece, other: G.Piece,
  different: {piece != other : G.Piece}) ->
  {U32.and(U32.and(mask, U32.not(G.piece_mask(piece))), G.piece_mask(other)) == U32.and(mask, G.piece_mask(other)) : U32}:
  match piece other:
    case G.O{} G.O{}:
      impossible_other(mask, G.O{}, G.O{}, different({==}))
    case G.O{} G.I{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.O{})), G.piece_mask(G.I{}))
    case G.O{} G.S{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.O{})), G.piece_mask(G.S{}))
    case G.O{} G.Z{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.O{})), G.piece_mask(G.Z{}))
    case G.O{} G.T{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.O{})), G.piece_mask(G.T{}))
    case G.O{} G.L{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.O{})), G.piece_mask(G.L{}))
    case G.O{} G.J{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.O{})), G.piece_mask(G.J{}))
    case G.I{} G.O{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.I{})), G.piece_mask(G.O{}))
    case G.I{} G.I{}:
      impossible_other(mask, G.I{}, G.I{}, different({==}))
    case G.I{} G.S{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.I{})), G.piece_mask(G.S{}))
    case G.I{} G.Z{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.I{})), G.piece_mask(G.Z{}))
    case G.I{} G.T{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.I{})), G.piece_mask(G.T{}))
    case G.I{} G.L{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.I{})), G.piece_mask(G.L{}))
    case G.I{} G.J{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.I{})), G.piece_mask(G.J{}))
    case G.S{} G.O{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.S{})), G.piece_mask(G.O{}))
    case G.S{} G.I{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.S{})), G.piece_mask(G.I{}))
    case G.S{} G.S{}:
      impossible_other(mask, G.S{}, G.S{}, different({==}))
    case G.S{} G.Z{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.S{})), G.piece_mask(G.Z{}))
    case G.S{} G.T{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.S{})), G.piece_mask(G.T{}))
    case G.S{} G.L{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.S{})), G.piece_mask(G.L{}))
    case G.S{} G.J{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.S{})), G.piece_mask(G.J{}))
    case G.Z{} G.O{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.Z{})), G.piece_mask(G.O{}))
    case G.Z{} G.I{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.Z{})), G.piece_mask(G.I{}))
    case G.Z{} G.S{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.Z{})), G.piece_mask(G.S{}))
    case G.Z{} G.Z{}:
      impossible_other(mask, G.Z{}, G.Z{}, different({==}))
    case G.Z{} G.T{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.Z{})), G.piece_mask(G.T{}))
    case G.Z{} G.L{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.Z{})), G.piece_mask(G.L{}))
    case G.Z{} G.J{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.Z{})), G.piece_mask(G.J{}))
    case G.T{} G.O{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.T{})), G.piece_mask(G.O{}))
    case G.T{} G.I{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.T{})), G.piece_mask(G.I{}))
    case G.T{} G.S{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.T{})), G.piece_mask(G.S{}))
    case G.T{} G.Z{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.T{})), G.piece_mask(G.Z{}))
    case G.T{} G.T{}:
      impossible_other(mask, G.T{}, G.T{}, different({==}))
    case G.T{} G.L{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.T{})), G.piece_mask(G.L{}))
    case G.T{} G.J{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.T{})), G.piece_mask(G.J{}))
    case G.L{} G.O{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.L{})), G.piece_mask(G.O{}))
    case G.L{} G.I{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.L{})), G.piece_mask(G.I{}))
    case G.L{} G.S{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.L{})), G.piece_mask(G.S{}))
    case G.L{} G.Z{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.L{})), G.piece_mask(G.Z{}))
    case G.L{} G.T{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.L{})), G.piece_mask(G.T{}))
    case G.L{} G.L{}:
      impossible_other(mask, G.L{}, G.L{}, different({==}))
    case G.L{} G.J{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.L{})), G.piece_mask(G.J{}))
    case G.J{} G.O{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.J{})), G.piece_mask(G.O{}))
    case G.J{} G.I{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.J{})), G.piece_mask(G.I{}))
    case G.J{} G.S{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.J{})), G.piece_mask(G.S{}))
    case G.J{} G.Z{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.J{})), G.piece_mask(G.Z{}))
    case G.J{} G.T{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.J{})), G.piece_mask(G.T{}))
    case G.J{} G.L{}:
      B.u32_and_assoc(mask, U32.not(G.piece_mask(G.J{})), G.piece_mask(G.L{}))
    case G.J{} G.J{}:
      impossible_other(mask, G.J{}, G.J{}, different({==}))

def draw_other_if(board: G.Board, +mask: U32, +piece: G.Piece, +other: G.Piece,
  different: {piece != other : G.Piece}, allowed: Bool) ->
  R.OtherPiece(mask, other, G.draw_if(board, mask, piece, allowed)):
  match allowed:
    case False{}: Unit{}
    case True{}: other_bits(mask, piece, other, different)

def draw_other(board: G.Board, +mask: U32, +piece: G.Piece, +other: G.Piece,
  different: {piece != other : G.Piece}) ->
  R.OtherPiece(G.refill(mask, U32.is_zero(mask)), other, G.draw(G.State{board, mask}, piece)):
  +bag = G.refill(mask, U32.is_zero(mask))
  draw_other_if(board, bag, piece, other, different, G.available(bag, piece))

def piece_member(piece: G.Piece) -> Keys.Member(G.Piece,piece,G.pieces()):
  match piece:
    case G.O{}: Inl{{==}}
    case G.I{}: Inr{Inl{{==}}}
    case G.S{}: Inr{Inr{Inl{{==}}}}
    case G.Z{}: Inr{Inr{Inr{Inl{{==}}}}}
    case G.T{}: Inr{Inr{Inr{Inr{Inl{{==}}}}}}
    case G.L{}: Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}
    case G.J{}: Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}

def first_piece(option: Maybe<&2,G.Piece>) -> G.Piece:
  match option:
    case None{}: G.O{}
    case Some{piece}: piece

def decode_mask(mask: U32) -> G.Piece:
  first_piece(List.get(&2,G.Piece,G.pieces(),U32.ctz(mask)))

def mask_roundtrip(piece: G.Piece) -> {decode_mask(G.piece_mask(piece)) == piece : G.Piece}:
  match piece:
    case G.O{}: {==}
    case G.I{}: {==}
    case G.S{}: {==}
    case G.Z{}: {==}
    case G.T{}: {==}
    case G.L{}: {==}
    case G.J{}: {==}

def mask_injective(+left: G.Piece, +right: G.Piece,
  same: {G.piece_mask(left) == G.piece_mask(right) : U32}) -> {left == right : G.Piece}:
  %mask_roundtrip(left) : {_ == right : G.Piece}
  %mask_roundtrip(right) : {decode_mask(G.piece_mask(left)) == _ : G.Piece}
  Equal.cong(U32,G.Piece,decode_mask,G.piece_mask(left),G.piece_mask(right),same)

def piece_case(-claim: G.Piece -> Type, piece: G.Piece,
  cases: claim(G.O{}) & claim(G.I{}) & claim(G.S{}) & claim(G.Z{}) & claim(G.T{}) & claim(G.L{}) & claim(G.J{})) ->
  claim(piece):
  match piece:
    case G.O{}:
      (a, b, c, d, e, f, g) = cases
      a
    case G.I{}:
      (a, b, c, d, e, f, g) = cases
      b
    case G.S{}:
      (a, b, c, d, e, f, g) = cases
      c
    case G.Z{}:
      (a, b, c, d, e, f, g) = cases
      d
    case G.T{}:
      (a, b, c, d, e, f, g) = cases
      e
    case G.L{}:
      (a, b, c, d, e, f, g) = cases
      f
    case G.J{}:
      (a, b, c, d, e, f, g) = cases
      g
