import Base
import ../Tetris/Game.bend as G
import ../Rules/State.bend as R
import ../Rules/Cells.bend as C
import ../Rules/History.bend as H
import ../Rules/BagHistory.bend as B
import ./Bag.bend as Bag
import ./Bits.bend as Bits
import ./History.bend as History
import ./Arithmetic.bend as A

def is_some(drawn: Maybe<&2, G.Turn>) -> Bool:
  match drawn:
    case None{}: False{}
    case Some{turn}: True{}

def remaining(drawn: Maybe<&2, G.Turn>) -> U32:
  match drawn:
    case None{}: 0
    case Some{G.Turn{board, mask, current}}: mask

def Facts(+start: U32, +piece: G.Piece, +end: U32) -> Data:
  Sigma<&2, &2, {B.presence(start, piece) == True{} : Bool}, _ => {end == U32.and(start, U32.not(G.piece_mask(piece))) : U32}>

def if_facts(+start: U32, +piece: G.Piece, +end: U32, allowed: Bool,
  aligned: {B.presence(start, piece) == allowed : Bool},
  accepted: {G.draw_if(G.empty(), start, piece, allowed) == Some{G.Turn{G.empty(), end, piece}} : Maybe<&2, G.Turn>}) -> Facts(start, piece, end):
  match allowed:
    case False{}:
      Empty.absurd(Facts(start, piece, end), A.false_true(Equal.cong(Maybe<&2, G.Turn>, Bool, value => is_some(value), None{}, Some{G.Turn{G.empty(), end, piece}}, accepted)))
    case True{}:
      (aligned, Equal.sym(U32, U32.and(start, U32.not(G.piece_mask(piece))), end,
        Equal.cong(Maybe<&2, G.Turn>, U32, value => remaining(value),
          Some{G.Turn{G.empty(), U32.and(start, U32.not(G.piece_mask(piece))), piece}}, Some{G.Turn{G.empty(), end, piece}}, accepted)))

def draw_nonempty(+start: U32, +piece: G.Piece, +nonempty: {U32.is_zero(start) == False{} : Bool}) ->
  {G.draw(G.State{G.empty(), start}, piece) == G.draw_if(G.empty(), start, piece, B.presence(start, piece)) : Maybe<&2, G.Turn>}:
  %Equal.sym(Bool, U32.is_zero(start), False{}, nonempty) :
    {R.draw_flags(G.empty(), start, piece, _) == G.draw_if(G.empty(), start, piece, B.presence(start, piece)) : Maybe<&2, G.Turn>}
  %Equal.sym(Bool, U32.is_zero(start), False{}, nonempty) :
    {G.draw_if(G.empty(), start, piece, U32.is_ne(U32.and(G.refill(start, _), G.piece_mask(piece)), 0)) == G.draw_if(G.empty(), start, piece, B.presence(start, piece)) : Maybe<&2, G.Turn>}
  {==}

def facts(+start: U32, +piece: G.Piece, +end: U32, nonempty: {U32.is_zero(start) == False{} : Bool},
  accepted: {G.draw(G.State{G.empty(), start}, piece) == Some{G.Turn{G.empty(), end, piece}} : Maybe<&2, G.Turn>}) -> Facts(start, piece, end):
  if_facts(start, piece, end, B.presence(start, piece), {==},
    Equal.trans(Maybe<&2, G.Turn>, G.draw_if(G.empty(), start, piece, B.presence(start, piece)), G.draw(G.State{G.empty(), start}, piece), Some{G.Turn{G.empty(), end, piece}},
      Equal.sym(Maybe<&2, G.Turn>, G.draw(G.State{G.empty(), start}, piece), G.draw_if(G.empty(), start, piece, B.presence(start, piece)), draw_nonempty(start, piece, nonempty)), accepted))

def fact_before(+start: U32, +piece: G.Piece, +end: U32, facts: Facts(start, piece, end)) -> {B.presence(start, piece) == True{} : Bool}:
  match facts:
    case (before, after): before

def fact_after(+start: U32, +piece: G.Piece, +end: U32, facts: Facts(start, piece, end)) -> {end == U32.and(start, U32.not(G.piece_mask(piece))) : U32}:
  match facts:
    case (before, after): after

def selected_absent(+start: U32, +piece: G.Piece, +end: U32, after: {end == U32.and(start, U32.not(G.piece_mask(piece))) : U32}) -> {B.presence(end, piece) == False{} : Bool}:
  Equal.trans(Bool, B.presence(end, piece), B.presence(U32.and(start, U32.not(G.piece_mask(piece))), piece), False{},
    Equal.cong(U32, Bool, value => B.presence(value, piece), end, U32.and(start, U32.not(G.piece_mask(piece))), after),
    Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(piece))), G.piece_mask(piece)), 0, Bits.u32_cleared_zero(start, G.piece_mask(piece))))

def transition(+start: U32, +end: U32, +piece: G.Piece, +query: G.Piece,
  before: {B.presence(start, piece) == True{} : Bool}, after: {end == U32.and(start, U32.not(G.piece_mask(piece))) : U32}) ->
  B.BitStep(B.same_piece(piece, query), B.presence(start, query), B.presence(end, query)):
  match piece query:
    case G.O{} G.O{}: (before, selected_absent(start, G.O{}, end, after))
    case G.O{} G.I{}: Equal.trans(Bool, B.presence(end, G.I{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.O{}))), G.I{}), B.presence(start, G.I{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.I{}), end, U32.and(start, U32.not(G.piece_mask(G.O{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.O{}))), G.piece_mask(G.I{})), U32.and(start, G.piece_mask(G.I{})), Bag.other_bits(start, G.O{}, G.I{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.I{}), G.O{}, G.I{}, equal)))))
    case G.O{} G.S{}: Equal.trans(Bool, B.presence(end, G.S{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.O{}))), G.S{}), B.presence(start, G.S{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.S{}), end, U32.and(start, U32.not(G.piece_mask(G.O{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.O{}))), G.piece_mask(G.S{})), U32.and(start, G.piece_mask(G.S{})), Bag.other_bits(start, G.O{}, G.S{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.S{}), G.O{}, G.S{}, equal)))))
    case G.O{} G.Z{}: Equal.trans(Bool, B.presence(end, G.Z{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.O{}))), G.Z{}), B.presence(start, G.Z{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.Z{}), end, U32.and(start, U32.not(G.piece_mask(G.O{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.O{}))), G.piece_mask(G.Z{})), U32.and(start, G.piece_mask(G.Z{})), Bag.other_bits(start, G.O{}, G.Z{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.Z{}), G.O{}, G.Z{}, equal)))))
    case G.O{} G.T{}: Equal.trans(Bool, B.presence(end, G.T{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.O{}))), G.T{}), B.presence(start, G.T{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.T{}), end, U32.and(start, U32.not(G.piece_mask(G.O{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.O{}))), G.piece_mask(G.T{})), U32.and(start, G.piece_mask(G.T{})), Bag.other_bits(start, G.O{}, G.T{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.T{}), G.O{}, G.T{}, equal)))))
    case G.O{} G.L{}: Equal.trans(Bool, B.presence(end, G.L{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.O{}))), G.L{}), B.presence(start, G.L{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.L{}), end, U32.and(start, U32.not(G.piece_mask(G.O{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.O{}))), G.piece_mask(G.L{})), U32.and(start, G.piece_mask(G.L{})), Bag.other_bits(start, G.O{}, G.L{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.L{}), G.O{}, G.L{}, equal)))))
    case G.O{} G.J{}: Equal.trans(Bool, B.presence(end, G.J{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.O{}))), G.J{}), B.presence(start, G.J{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.J{}), end, U32.and(start, U32.not(G.piece_mask(G.O{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.O{}))), G.piece_mask(G.J{})), U32.and(start, G.piece_mask(G.J{})), Bag.other_bits(start, G.O{}, G.J{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.J{}), G.O{}, G.J{}, equal)))))
    case G.I{} G.O{}: Equal.trans(Bool, B.presence(end, G.O{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.I{}))), G.O{}), B.presence(start, G.O{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.O{}), end, U32.and(start, U32.not(G.piece_mask(G.I{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.I{}))), G.piece_mask(G.O{})), U32.and(start, G.piece_mask(G.O{})), Bag.other_bits(start, G.I{}, G.O{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.O{}), G.I{}, G.O{}, equal)))))
    case G.I{} G.I{}: (before, selected_absent(start, G.I{}, end, after))
    case G.I{} G.S{}: Equal.trans(Bool, B.presence(end, G.S{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.I{}))), G.S{}), B.presence(start, G.S{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.S{}), end, U32.and(start, U32.not(G.piece_mask(G.I{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.I{}))), G.piece_mask(G.S{})), U32.and(start, G.piece_mask(G.S{})), Bag.other_bits(start, G.I{}, G.S{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.S{}), G.I{}, G.S{}, equal)))))
    case G.I{} G.Z{}: Equal.trans(Bool, B.presence(end, G.Z{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.I{}))), G.Z{}), B.presence(start, G.Z{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.Z{}), end, U32.and(start, U32.not(G.piece_mask(G.I{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.I{}))), G.piece_mask(G.Z{})), U32.and(start, G.piece_mask(G.Z{})), Bag.other_bits(start, G.I{}, G.Z{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.Z{}), G.I{}, G.Z{}, equal)))))
    case G.I{} G.T{}: Equal.trans(Bool, B.presence(end, G.T{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.I{}))), G.T{}), B.presence(start, G.T{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.T{}), end, U32.and(start, U32.not(G.piece_mask(G.I{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.I{}))), G.piece_mask(G.T{})), U32.and(start, G.piece_mask(G.T{})), Bag.other_bits(start, G.I{}, G.T{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.T{}), G.I{}, G.T{}, equal)))))
    case G.I{} G.L{}: Equal.trans(Bool, B.presence(end, G.L{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.I{}))), G.L{}), B.presence(start, G.L{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.L{}), end, U32.and(start, U32.not(G.piece_mask(G.I{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.I{}))), G.piece_mask(G.L{})), U32.and(start, G.piece_mask(G.L{})), Bag.other_bits(start, G.I{}, G.L{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.L{}), G.I{}, G.L{}, equal)))))
    case G.I{} G.J{}: Equal.trans(Bool, B.presence(end, G.J{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.I{}))), G.J{}), B.presence(start, G.J{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.J{}), end, U32.and(start, U32.not(G.piece_mask(G.I{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.I{}))), G.piece_mask(G.J{})), U32.and(start, G.piece_mask(G.J{})), Bag.other_bits(start, G.I{}, G.J{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.J{}), G.I{}, G.J{}, equal)))))
    case G.S{} G.O{}: Equal.trans(Bool, B.presence(end, G.O{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.S{}))), G.O{}), B.presence(start, G.O{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.O{}), end, U32.and(start, U32.not(G.piece_mask(G.S{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.S{}))), G.piece_mask(G.O{})), U32.and(start, G.piece_mask(G.O{})), Bag.other_bits(start, G.S{}, G.O{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.O{}), G.S{}, G.O{}, equal)))))
    case G.S{} G.I{}: Equal.trans(Bool, B.presence(end, G.I{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.S{}))), G.I{}), B.presence(start, G.I{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.I{}), end, U32.and(start, U32.not(G.piece_mask(G.S{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.S{}))), G.piece_mask(G.I{})), U32.and(start, G.piece_mask(G.I{})), Bag.other_bits(start, G.S{}, G.I{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.I{}), G.S{}, G.I{}, equal)))))
    case G.S{} G.S{}: (before, selected_absent(start, G.S{}, end, after))
    case G.S{} G.Z{}: Equal.trans(Bool, B.presence(end, G.Z{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.S{}))), G.Z{}), B.presence(start, G.Z{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.Z{}), end, U32.and(start, U32.not(G.piece_mask(G.S{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.S{}))), G.piece_mask(G.Z{})), U32.and(start, G.piece_mask(G.Z{})), Bag.other_bits(start, G.S{}, G.Z{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.Z{}), G.S{}, G.Z{}, equal)))))
    case G.S{} G.T{}: Equal.trans(Bool, B.presence(end, G.T{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.S{}))), G.T{}), B.presence(start, G.T{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.T{}), end, U32.and(start, U32.not(G.piece_mask(G.S{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.S{}))), G.piece_mask(G.T{})), U32.and(start, G.piece_mask(G.T{})), Bag.other_bits(start, G.S{}, G.T{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.T{}), G.S{}, G.T{}, equal)))))
    case G.S{} G.L{}: Equal.trans(Bool, B.presence(end, G.L{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.S{}))), G.L{}), B.presence(start, G.L{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.L{}), end, U32.and(start, U32.not(G.piece_mask(G.S{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.S{}))), G.piece_mask(G.L{})), U32.and(start, G.piece_mask(G.L{})), Bag.other_bits(start, G.S{}, G.L{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.L{}), G.S{}, G.L{}, equal)))))
    case G.S{} G.J{}: Equal.trans(Bool, B.presence(end, G.J{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.S{}))), G.J{}), B.presence(start, G.J{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.J{}), end, U32.and(start, U32.not(G.piece_mask(G.S{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.S{}))), G.piece_mask(G.J{})), U32.and(start, G.piece_mask(G.J{})), Bag.other_bits(start, G.S{}, G.J{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.J{}), G.S{}, G.J{}, equal)))))
    case G.Z{} G.O{}: Equal.trans(Bool, B.presence(end, G.O{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.Z{}))), G.O{}), B.presence(start, G.O{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.O{}), end, U32.and(start, U32.not(G.piece_mask(G.Z{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.Z{}))), G.piece_mask(G.O{})), U32.and(start, G.piece_mask(G.O{})), Bag.other_bits(start, G.Z{}, G.O{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.O{}), G.Z{}, G.O{}, equal)))))
    case G.Z{} G.I{}: Equal.trans(Bool, B.presence(end, G.I{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.Z{}))), G.I{}), B.presence(start, G.I{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.I{}), end, U32.and(start, U32.not(G.piece_mask(G.Z{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.Z{}))), G.piece_mask(G.I{})), U32.and(start, G.piece_mask(G.I{})), Bag.other_bits(start, G.Z{}, G.I{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.I{}), G.Z{}, G.I{}, equal)))))
    case G.Z{} G.S{}: Equal.trans(Bool, B.presence(end, G.S{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.Z{}))), G.S{}), B.presence(start, G.S{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.S{}), end, U32.and(start, U32.not(G.piece_mask(G.Z{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.Z{}))), G.piece_mask(G.S{})), U32.and(start, G.piece_mask(G.S{})), Bag.other_bits(start, G.Z{}, G.S{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.S{}), G.Z{}, G.S{}, equal)))))
    case G.Z{} G.Z{}: (before, selected_absent(start, G.Z{}, end, after))
    case G.Z{} G.T{}: Equal.trans(Bool, B.presence(end, G.T{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.Z{}))), G.T{}), B.presence(start, G.T{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.T{}), end, U32.and(start, U32.not(G.piece_mask(G.Z{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.Z{}))), G.piece_mask(G.T{})), U32.and(start, G.piece_mask(G.T{})), Bag.other_bits(start, G.Z{}, G.T{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.T{}), G.Z{}, G.T{}, equal)))))
    case G.Z{} G.L{}: Equal.trans(Bool, B.presence(end, G.L{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.Z{}))), G.L{}), B.presence(start, G.L{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.L{}), end, U32.and(start, U32.not(G.piece_mask(G.Z{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.Z{}))), G.piece_mask(G.L{})), U32.and(start, G.piece_mask(G.L{})), Bag.other_bits(start, G.Z{}, G.L{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.L{}), G.Z{}, G.L{}, equal)))))
    case G.Z{} G.J{}: Equal.trans(Bool, B.presence(end, G.J{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.Z{}))), G.J{}), B.presence(start, G.J{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.J{}), end, U32.and(start, U32.not(G.piece_mask(G.Z{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.Z{}))), G.piece_mask(G.J{})), U32.and(start, G.piece_mask(G.J{})), Bag.other_bits(start, G.Z{}, G.J{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.J{}), G.Z{}, G.J{}, equal)))))
    case G.T{} G.O{}: Equal.trans(Bool, B.presence(end, G.O{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.T{}))), G.O{}), B.presence(start, G.O{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.O{}), end, U32.and(start, U32.not(G.piece_mask(G.T{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.T{}))), G.piece_mask(G.O{})), U32.and(start, G.piece_mask(G.O{})), Bag.other_bits(start, G.T{}, G.O{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.O{}), G.T{}, G.O{}, equal)))))
    case G.T{} G.I{}: Equal.trans(Bool, B.presence(end, G.I{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.T{}))), G.I{}), B.presence(start, G.I{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.I{}), end, U32.and(start, U32.not(G.piece_mask(G.T{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.T{}))), G.piece_mask(G.I{})), U32.and(start, G.piece_mask(G.I{})), Bag.other_bits(start, G.T{}, G.I{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.I{}), G.T{}, G.I{}, equal)))))
    case G.T{} G.S{}: Equal.trans(Bool, B.presence(end, G.S{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.T{}))), G.S{}), B.presence(start, G.S{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.S{}), end, U32.and(start, U32.not(G.piece_mask(G.T{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.T{}))), G.piece_mask(G.S{})), U32.and(start, G.piece_mask(G.S{})), Bag.other_bits(start, G.T{}, G.S{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.S{}), G.T{}, G.S{}, equal)))))
    case G.T{} G.Z{}: Equal.trans(Bool, B.presence(end, G.Z{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.T{}))), G.Z{}), B.presence(start, G.Z{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.Z{}), end, U32.and(start, U32.not(G.piece_mask(G.T{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.T{}))), G.piece_mask(G.Z{})), U32.and(start, G.piece_mask(G.Z{})), Bag.other_bits(start, G.T{}, G.Z{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.Z{}), G.T{}, G.Z{}, equal)))))
    case G.T{} G.T{}: (before, selected_absent(start, G.T{}, end, after))
    case G.T{} G.L{}: Equal.trans(Bool, B.presence(end, G.L{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.T{}))), G.L{}), B.presence(start, G.L{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.L{}), end, U32.and(start, U32.not(G.piece_mask(G.T{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.T{}))), G.piece_mask(G.L{})), U32.and(start, G.piece_mask(G.L{})), Bag.other_bits(start, G.T{}, G.L{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.L{}), G.T{}, G.L{}, equal)))))
    case G.T{} G.J{}: Equal.trans(Bool, B.presence(end, G.J{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.T{}))), G.J{}), B.presence(start, G.J{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.J{}), end, U32.and(start, U32.not(G.piece_mask(G.T{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.T{}))), G.piece_mask(G.J{})), U32.and(start, G.piece_mask(G.J{})), Bag.other_bits(start, G.T{}, G.J{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.J{}), G.T{}, G.J{}, equal)))))
    case G.L{} G.O{}: Equal.trans(Bool, B.presence(end, G.O{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.L{}))), G.O{}), B.presence(start, G.O{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.O{}), end, U32.and(start, U32.not(G.piece_mask(G.L{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.L{}))), G.piece_mask(G.O{})), U32.and(start, G.piece_mask(G.O{})), Bag.other_bits(start, G.L{}, G.O{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.O{}), G.L{}, G.O{}, equal)))))
    case G.L{} G.I{}: Equal.trans(Bool, B.presence(end, G.I{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.L{}))), G.I{}), B.presence(start, G.I{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.I{}), end, U32.and(start, U32.not(G.piece_mask(G.L{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.L{}))), G.piece_mask(G.I{})), U32.and(start, G.piece_mask(G.I{})), Bag.other_bits(start, G.L{}, G.I{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.I{}), G.L{}, G.I{}, equal)))))
    case G.L{} G.S{}: Equal.trans(Bool, B.presence(end, G.S{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.L{}))), G.S{}), B.presence(start, G.S{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.S{}), end, U32.and(start, U32.not(G.piece_mask(G.L{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.L{}))), G.piece_mask(G.S{})), U32.and(start, G.piece_mask(G.S{})), Bag.other_bits(start, G.L{}, G.S{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.S{}), G.L{}, G.S{}, equal)))))
    case G.L{} G.Z{}: Equal.trans(Bool, B.presence(end, G.Z{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.L{}))), G.Z{}), B.presence(start, G.Z{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.Z{}), end, U32.and(start, U32.not(G.piece_mask(G.L{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.L{}))), G.piece_mask(G.Z{})), U32.and(start, G.piece_mask(G.Z{})), Bag.other_bits(start, G.L{}, G.Z{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.Z{}), G.L{}, G.Z{}, equal)))))
    case G.L{} G.T{}: Equal.trans(Bool, B.presence(end, G.T{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.L{}))), G.T{}), B.presence(start, G.T{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.T{}), end, U32.and(start, U32.not(G.piece_mask(G.L{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.L{}))), G.piece_mask(G.T{})), U32.and(start, G.piece_mask(G.T{})), Bag.other_bits(start, G.L{}, G.T{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.T{}), G.L{}, G.T{}, equal)))))
    case G.L{} G.L{}: (before, selected_absent(start, G.L{}, end, after))
    case G.L{} G.J{}: Equal.trans(Bool, B.presence(end, G.J{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.L{}))), G.J{}), B.presence(start, G.J{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.J{}), end, U32.and(start, U32.not(G.piece_mask(G.L{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.L{}))), G.piece_mask(G.J{})), U32.and(start, G.piece_mask(G.J{})), Bag.other_bits(start, G.L{}, G.J{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.J{}), G.L{}, G.J{}, equal)))))
    case G.J{} G.O{}: Equal.trans(Bool, B.presence(end, G.O{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.J{}))), G.O{}), B.presence(start, G.O{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.O{}), end, U32.and(start, U32.not(G.piece_mask(G.J{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.J{}))), G.piece_mask(G.O{})), U32.and(start, G.piece_mask(G.O{})), Bag.other_bits(start, G.J{}, G.O{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.O{}), G.J{}, G.O{}, equal)))))
    case G.J{} G.I{}: Equal.trans(Bool, B.presence(end, G.I{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.J{}))), G.I{}), B.presence(start, G.I{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.I{}), end, U32.and(start, U32.not(G.piece_mask(G.J{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.J{}))), G.piece_mask(G.I{})), U32.and(start, G.piece_mask(G.I{})), Bag.other_bits(start, G.J{}, G.I{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.I{}), G.J{}, G.I{}, equal)))))
    case G.J{} G.S{}: Equal.trans(Bool, B.presence(end, G.S{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.J{}))), G.S{}), B.presence(start, G.S{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.S{}), end, U32.and(start, U32.not(G.piece_mask(G.J{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.J{}))), G.piece_mask(G.S{})), U32.and(start, G.piece_mask(G.S{})), Bag.other_bits(start, G.J{}, G.S{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.S{}), G.J{}, G.S{}, equal)))))
    case G.J{} G.Z{}: Equal.trans(Bool, B.presence(end, G.Z{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.J{}))), G.Z{}), B.presence(start, G.Z{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.Z{}), end, U32.and(start, U32.not(G.piece_mask(G.J{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.J{}))), G.piece_mask(G.Z{})), U32.and(start, G.piece_mask(G.Z{})), Bag.other_bits(start, G.J{}, G.Z{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.Z{}), G.J{}, G.Z{}, equal)))))
    case G.J{} G.T{}: Equal.trans(Bool, B.presence(end, G.T{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.J{}))), G.T{}), B.presence(start, G.T{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.T{}), end, U32.and(start, U32.not(G.piece_mask(G.J{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.J{}))), G.piece_mask(G.T{})), U32.and(start, G.piece_mask(G.T{})), Bag.other_bits(start, G.J{}, G.T{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.T{}), G.J{}, G.T{}, equal)))))
    case G.J{} G.L{}: Equal.trans(Bool, B.presence(end, G.L{}), B.presence(U32.and(start, U32.not(G.piece_mask(G.J{}))), G.L{}), B.presence(start, G.L{}),
        Equal.cong(U32, Bool, value => B.presence(value, G.L{}), end, U32.and(start, U32.not(G.piece_mask(G.J{}))), after),
        Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.and(U32.and(start, U32.not(G.piece_mask(G.J{}))), G.piece_mask(G.L{})), U32.and(start, G.piece_mask(G.L{})), Bag.other_bits(start, G.J{}, G.L{}, equal => A.false_true(Equal.cong(G.Piece, Bool, value => B.same_piece(value, G.L{}), G.J{}, G.L{}, equal)))))
    case G.J{} G.J{}: (before, selected_absent(start, G.J{}, end, after))

def aggregate(+hit: Bool, +before: Bool, +after: Bool, +count: Nat, +end: Bool,
  transition: B.BitStep(hit, before, after), child: {Nat.add(count, C.weight(end)) == C.weight(after) : Nat}) ->
  {Nat.add(C.weight(hit), Nat.add(count, C.weight(end))) == C.weight(before) : Nat}:
  match hit:
    case False{}:
      Equal.trans(Nat, Nat.add(count, C.weight(end)), C.weight(after), C.weight(before), child,
        Equal.cong(Bool, Nat, value => C.weight(value), after, before, transition))
    case True{}:
      match transition:
        case (present, absent):
          Equal.trans(Nat, 1n+Nat.add(count, C.weight(end)), 1n+C.weight(after), C.weight(before),
            Equal.cong(Nat, Nat, value => 1n+value, Nat.add(count, C.weight(end)), C.weight(after), child),
            Equal.trans(Nat, 1n+C.weight(after), 1n, C.weight(before),
              Equal.cong(Bool, Nat, value => 1n+C.weight(value), after, False{}, absent),
              Equal.sym(Nat, C.weight(before), 1n, Equal.cong(Bool, Nat, value => C.weight(value), before, True{}, present))))

def Joint(+records: +List<H.BagDraw>, +query: G.Piece, +start: U32, +end: U32) -> Type:
  {Nat.add(H.length(records), C.column_count(end)) == C.column_count(start) : Nat} &
  {Nat.add(B.occurrences(records, query), C.weight(B.presence(end, query))) == C.weight(B.presence(start, query)) : Nat}

def lift_joint(+tail: +List<H.BagDraw>, +query: G.Piece, +start: U32, +after: U32, +end: U32, +piece: G.Piece,
  +nonempty: {U32.is_zero(start) == False{} : Bool},
  +accepted: {G.draw(G.State{G.empty(), start}, piece) == Some{G.Turn{G.empty(), after, piece}} : Maybe<&2, G.Turn>},
  child: Joint(tail, query, after, end)) -> Joint(Con{H.BagDraw{piece, after}, tail}, query, start, end):
  match child:
    case (counted, named):
      +step_facts = facts(start, piece, after, nonempty, accepted)
      (Equal.trans(Nat, 1n+Nat.add(H.length(tail), C.column_count(end)), 1n+C.column_count(after), C.column_count(start),
        Equal.cong(Nat, Nat, value => 1n+value, Nat.add(H.length(tail), C.column_count(end)), C.column_count(after), counted), History.step(start, piece, after, nonempty, accepted)),
       Equal.trans(Nat, Nat.add(Nat.add(C.weight(B.same_piece(piece, query)), B.occurrences(tail, query)), C.weight(B.presence(end, query))),
         Nat.add(C.weight(B.same_piece(piece, query)), Nat.add(B.occurrences(tail, query), C.weight(B.presence(end, query)))), C.weight(B.presence(start, query)),
         A.add_assoc(C.weight(B.same_piece(piece, query)), B.occurrences(tail, query), C.weight(B.presence(end, query))),
         aggregate(B.same_piece(piece, query), B.presence(start, query), B.presence(after, query), B.occurrences(tail, query), B.presence(end, query),
           transition(start, after, piece, query, fact_before(start, piece, after, step_facts), fact_after(start, piece, after, step_facts)), named)))

def joint(+records: +List<H.BagDraw>, +query: G.Piece, +start: U32, +end: U32, epoch: H.Epoch(start, records, end)) -> Joint(records, query, start, end):
  match records:
    case Nil{}:
      +same = {epoch : {start == end : U32}}
      (Equal.sym(Nat, C.column_count(start), C.column_count(end), Equal.cong(U32, Nat, value => C.column_count(value), start, end, same)),
       Equal.sym(Nat, C.weight(B.presence(start, query)), C.weight(B.presence(end, query)), Equal.cong(U32, Nat, value => C.weight(B.presence(value, query)), start, end, same)))
    case Con{H.BagDraw{+piece, +remaining}, +tail}:
      (nonempty, accepted, child) = epoch
      lift_joint(tail, query, start, remaining, end, piece, nonempty, accepted, joint(tail, query, remaining, end, child))

def empty_weight(query: G.Piece) -> {C.weight(B.presence(0, query)) == 0n : Nat}:
  match query:
    case G.O{}: {==}
    case G.I{}: {==}
    case G.S{}: {==}
    case G.Z{}: {==}
    case G.T{}: {==}
    case G.L{}: {==}
    case G.J{}: {==}

def full_weight(query: G.Piece) -> {C.weight(B.presence(127, query)) == 1n : Nat}:
  match query:
    case G.O{}: {==}
    case G.I{}: {==}
    case G.S{}: {==}
    case G.Z{}: {==}
    case G.T{}: {==}
    case G.L{}: {==}
    case G.J{}: {==}

def empty_plus(+n: Nat, +query: G.Piece) -> {Nat.add(n, C.weight(B.presence(0, query))) == n : Nat}:
  Equal.trans(Nat, Nat.add(n, C.weight(B.presence(0, query))), Nat.add(n, 0n), n,
    Equal.cong(Nat, Nat, value => Nat.add(n, value), C.weight(B.presence(0, query)), 0n, empty_weight(query)), A.add_zero(n))

def normalize_named(+n: Nat, +query: G.Piece, named: {Nat.add(n, C.weight(B.presence(0, query))) == C.weight(B.presence(127, query)) : Nat}) -> {n == 1n : Nat}:
  Equal.trans(Nat, n, Nat.add(n, C.weight(B.presence(0, query))), 1n,
    Equal.sym(Nat, Nat.add(n, C.weight(B.presence(0, query))), n, empty_plus(n, query)),
    Equal.trans(Nat, Nat.add(n, C.weight(B.presence(0, query))), C.weight(B.presence(127, query)), 1n, named, full_weight(query)))

def full_finish(+records: +List<H.BagDraw>, +query: G.Piece, result: Joint(records, query, 127, 0)) -> B.BagSummary(records, query):
  match result:
    case (counted, named):
      (Equal.trans(Nat, H.length(records), Nat.add(H.length(records), 0n), 7n,
        Equal.sym(Nat, Nat.add(H.length(records), 0n), H.length(records), A.add_zero(H.length(records))), counted),
       normalize_named(B.occurrences(records, query), query, named))

def full_bag(+records: +List<H.BagDraw>, +query: G.Piece, epoch: H.Epoch(127, records, 0)) -> B.BagSummary(records, query):
  full_finish(records, query, joint(records, query, 127, 0, epoch))

def batches(+records: +List<+List<H.BagDraw>>, +query: G.Piece, history: B.Batches(records)) -> B.AllOnce(records, query):
  match records:
    case Nil{}: Unit{}
    case Con{+head, +tail}:
      (epoch, rest) = history
      (full_bag(head, query, epoch), batches(tail, query, rest))

def prefix_finish(+records: +List<H.BagDraw>, +query: G.Piece, +end: U32, result: Joint(records, query, 127, end)) ->
  {Nat.is_le(B.occurrences(records, query), 1n) == True{} : Bool}:
  match result:
    case (counted, named):
      %Equal.trans(Nat, Nat.add(B.occurrences(records, query), C.weight(B.presence(end, query))), C.weight(B.presence(127, query)), 1n, named, full_weight(query)) :
        {Nat.is_le(B.occurrences(records, query), _) == True{} : Bool}
      History.le_add(B.occurrences(records, query), C.weight(B.presence(end, query)))

def prefix(+records: +List<H.BagDraw>, +query: G.Piece, +end: U32, epoch: H.Epoch(127, records, end)) ->
  {Nat.is_le(B.occurrences(records, query), 1n) == True{} : Bool}:
  prefix_finish(records, query, end, joint(records, query, 127, end, epoch))
