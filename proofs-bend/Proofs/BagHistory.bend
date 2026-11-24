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

def same_refl(piece: G.Piece) -> {B.same_piece(piece, piece) == True{} : Bool}:
  match piece:
    case G.O{}: {==}
    case G.I{}: {==}
    case G.S{}: {==}
    case G.Z{}: {==}
    case G.T{}: {==}
    case G.L{}: {==}
    case G.J{}: {==}

def different(+piece: G.Piece, +query: G.Piece, no: {B.same_piece(piece, query) == False{} : Bool}) ->
  {piece != query : G.Piece}:
  equal => A.false_true(Equal.trans(Bool, False{}, B.same_piece(piece, query), True{},
    Equal.sym(Bool, B.same_piece(piece, query), False{}, no),
    Equal.trans(Bool, B.same_piece(piece, query), B.same_piece(query, query), True{},
      Equal.cong(G.Piece, Bool, value => B.same_piece(value, query), piece, query, equal), same_refl(query))))

# One preservation argument handles every unequal pair of named pieces.
def other_transition(+start: U32, +end: U32, +piece: G.Piece, +query: G.Piece,
  after: {end == U32.and(start, U32.not(G.piece_mask(piece))) : U32},
  no: {B.same_piece(piece, query) == False{} : Bool}) -> {B.presence(end, query) == B.presence(start, query) : Bool}:
  Equal.trans(Bool, B.presence(end, query), B.presence(U32.and(start, U32.not(G.piece_mask(piece))), query), B.presence(start, query),
    Equal.cong(U32, Bool, value => B.presence(value, query), end, U32.and(start, U32.not(G.piece_mask(piece))), after),
    Equal.cong(U32, Bool, value => U32.is_ne(value, 0),
      U32.and(U32.and(start, U32.not(G.piece_mask(piece))), G.piece_mask(query)), U32.and(start, G.piece_mask(query)),
      Bag.other_bits(start, piece, query, different(piece, query, no))))

def transition(+start: U32, +end: U32, +piece: G.Piece, +query: G.Piece,
  before: {B.presence(start, piece) == True{} : Bool}, after: {end == U32.and(start, U32.not(G.piece_mask(piece))) : U32}) ->
  B.BitStep(B.same_piece(piece, query), B.presence(start, query), B.presence(end, query)):
  match piece query:
    case G.O{} G.O{}: (before, selected_absent(start, G.O{}, end, after))
    case G.O{} G.I{}: other_transition(start, end, G.O{}, G.I{}, after, {==})
    case G.O{} G.S{}: other_transition(start, end, G.O{}, G.S{}, after, {==})
    case G.O{} G.Z{}: other_transition(start, end, G.O{}, G.Z{}, after, {==})
    case G.O{} G.T{}: other_transition(start, end, G.O{}, G.T{}, after, {==})
    case G.O{} G.L{}: other_transition(start, end, G.O{}, G.L{}, after, {==})
    case G.O{} G.J{}: other_transition(start, end, G.O{}, G.J{}, after, {==})
    case G.I{} G.O{}: other_transition(start, end, G.I{}, G.O{}, after, {==})
    case G.I{} G.I{}: (before, selected_absent(start, G.I{}, end, after))
    case G.I{} G.S{}: other_transition(start, end, G.I{}, G.S{}, after, {==})
    case G.I{} G.Z{}: other_transition(start, end, G.I{}, G.Z{}, after, {==})
    case G.I{} G.T{}: other_transition(start, end, G.I{}, G.T{}, after, {==})
    case G.I{} G.L{}: other_transition(start, end, G.I{}, G.L{}, after, {==})
    case G.I{} G.J{}: other_transition(start, end, G.I{}, G.J{}, after, {==})
    case G.S{} G.O{}: other_transition(start, end, G.S{}, G.O{}, after, {==})
    case G.S{} G.I{}: other_transition(start, end, G.S{}, G.I{}, after, {==})
    case G.S{} G.S{}: (before, selected_absent(start, G.S{}, end, after))
    case G.S{} G.Z{}: other_transition(start, end, G.S{}, G.Z{}, after, {==})
    case G.S{} G.T{}: other_transition(start, end, G.S{}, G.T{}, after, {==})
    case G.S{} G.L{}: other_transition(start, end, G.S{}, G.L{}, after, {==})
    case G.S{} G.J{}: other_transition(start, end, G.S{}, G.J{}, after, {==})
    case G.Z{} G.O{}: other_transition(start, end, G.Z{}, G.O{}, after, {==})
    case G.Z{} G.I{}: other_transition(start, end, G.Z{}, G.I{}, after, {==})
    case G.Z{} G.S{}: other_transition(start, end, G.Z{}, G.S{}, after, {==})
    case G.Z{} G.Z{}: (before, selected_absent(start, G.Z{}, end, after))
    case G.Z{} G.T{}: other_transition(start, end, G.Z{}, G.T{}, after, {==})
    case G.Z{} G.L{}: other_transition(start, end, G.Z{}, G.L{}, after, {==})
    case G.Z{} G.J{}: other_transition(start, end, G.Z{}, G.J{}, after, {==})
    case G.T{} G.O{}: other_transition(start, end, G.T{}, G.O{}, after, {==})
    case G.T{} G.I{}: other_transition(start, end, G.T{}, G.I{}, after, {==})
    case G.T{} G.S{}: other_transition(start, end, G.T{}, G.S{}, after, {==})
    case G.T{} G.Z{}: other_transition(start, end, G.T{}, G.Z{}, after, {==})
    case G.T{} G.T{}: (before, selected_absent(start, G.T{}, end, after))
    case G.T{} G.L{}: other_transition(start, end, G.T{}, G.L{}, after, {==})
    case G.T{} G.J{}: other_transition(start, end, G.T{}, G.J{}, after, {==})
    case G.L{} G.O{}: other_transition(start, end, G.L{}, G.O{}, after, {==})
    case G.L{} G.I{}: other_transition(start, end, G.L{}, G.I{}, after, {==})
    case G.L{} G.S{}: other_transition(start, end, G.L{}, G.S{}, after, {==})
    case G.L{} G.Z{}: other_transition(start, end, G.L{}, G.Z{}, after, {==})
    case G.L{} G.T{}: other_transition(start, end, G.L{}, G.T{}, after, {==})
    case G.L{} G.L{}: (before, selected_absent(start, G.L{}, end, after))
    case G.L{} G.J{}: other_transition(start, end, G.L{}, G.J{}, after, {==})
    case G.J{} G.O{}: other_transition(start, end, G.J{}, G.O{}, after, {==})
    case G.J{} G.I{}: other_transition(start, end, G.J{}, G.I{}, after, {==})
    case G.J{} G.S{}: other_transition(start, end, G.J{}, G.S{}, after, {==})
    case G.J{} G.Z{}: other_transition(start, end, G.J{}, G.Z{}, after, {==})
    case G.J{} G.T{}: other_transition(start, end, G.J{}, G.T{}, after, {==})
    case G.J{} G.L{}: other_transition(start, end, G.J{}, G.L{}, after, {==})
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
