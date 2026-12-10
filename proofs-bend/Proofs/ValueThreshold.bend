# Threshold superlevel monotonicity for the value continuation operator.
#
# Research question: for arbitrary pure scores on complete visible Game.Turn
# values and a positive threshold c = 1n+lower, Value.continuation at c depends
# only on the c-superlevel set, and the continuation operator is monotone under
# inclusion of superlevel sets.
#
# Pointwise inclusion hypothesis (over every Game.Turn value):
#   incl(turn): AtLeast(c, scoreF(ctxF, turn)) -> AtLeast(c, scoreG(ctxG, turn))
# plus a cap hypothesis capIncl: AtLeast(c, capF) -> AtLeast(c, capG) for the
# unavailable-draw identity. Same-cap/same-score reuse passes identities.
# Score contexts stay generic: two independent ~DF/~scoreF and ~DG/~scoreG.
#
# Quantifier order is preserved throughout: threshold_best decomposes a passing
# maximum into ONE passing branch (player choice on the current draw), and
# threshold_rating/threshold_floor then check EVERY legal next draw (adversary
# universal) via the floor over Game.pieces(). Choosing a separate move per
# later draw would reverse the quantifiers and is not proved here.
#
# Proof bodies follow Proofs/Value.bend (min/max threshold analysis, or
# introduction/elimination, structural induction on piece and move lists).
# The min side uses only Proofs/Arithmetic.bend order lemmas; the max side
# repeats the small Boolean case analysis locally so this file imports no
# existing proof bodies.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Value.bend as V
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C
import ./ValueThresholdLaws.bend as Laws
import ./Value.bend as VP
import ./Arithmetic.bend as A

# A passing draw rating transfers across scores: unavailable draws use the cap
# hypothesis, available draws use the pointwise turn hypothesis.

def threshold_draw(~DF: Data, ~scoreF: DF -> G.Turn -> Nat, ~DG: Data, ~scoreG: DG -> G.Turn -> Nat,
  ~ctxF: DF, ~ctxG: DG, ~lower: Nat, ~capF: Nat, ~capG: Nat,
  ~capIncl: V.AtLeast(1n+lower, capF) -> V.AtLeast(1n+lower, capG),
  ~incl: @+turn: G.Turn -> V.AtLeast(1n+lower, scoreF(ctxF, turn)) -> V.AtLeast(1n+lower, scoreG(ctxG, turn)),
  +drawn: Maybe<&2, G.Turn>,
  passing: V.AtLeast(1n+lower, V.draw_rating(~DF, ~scoreF, ctxF, capF, drawn))) ->
  V.AtLeast(1n+lower, V.draw_rating(~DG, ~scoreG, ctxG, capG, drawn)):
  match drawn:
    case None{}: capIncl(passing)
    case Some{turn}: incl(turn, passing)

# A passing floor transfers across scores: a passing minimum passes on every
# listed draw, each transfers by induction, and the minima recombine.

def threshold_floor(~DF: Data, ~scoreF: DF -> G.Turn -> Nat, ~DG: Data, ~scoreG: DG -> G.Turn -> Nat,
  ~ctxF: DF, ~ctxG: DG, ~lower: Nat, ~capF: Nat, ~capG: Nat,
  ~capIncl: V.AtLeast(1n+lower, capF) -> V.AtLeast(1n+lower, capG),
  ~incl: @+turn: G.Turn -> V.AtLeast(1n+lower, scoreF(ctxF, turn)) -> V.AtLeast(1n+lower, scoreG(ctxG, turn)),
  +pieces: +List<G.Piece>, +state: G.State,
  +passing: V.AtLeast(1n+lower, V.floor(~DF, ~scoreF, ctxF, capF, pieces, state))) ->
  V.AtLeast(1n+lower, V.floor(~DG, ~scoreG, ctxG, capG, pieces, state)):
  match pieces:
    case Nil{}: capIncl(passing)
    case Con{+piece, +rest}:
      +drawn = G.draw(state, piece)
      +headF = V.draw_rating(~DF, ~scoreF, ctxF, capF, drawn)
      +tailF = V.floor(~DF, ~scoreF, ctxF, capF, rest, state)
      +headG = V.draw_rating(~DG, ~scoreG, ctxG, capG, drawn)
      +tailG = V.floor(~DG, ~scoreG, ctxG, capG, rest, state)
      A.min_lower(1n+lower, headG, tailG,
        threshold_draw(~DF, ~scoreF, ~DG, ~scoreG, ~ctxF, ~ctxG, ~lower, ~capF, ~capG, ~capIncl, ~incl, drawn,
          A.le_trans(1n+lower, Nat.min(headF, tailF), headF, passing, A.min_le_l(headF, tailF))),
        threshold_floor(~DF, ~scoreF, ~DG, ~scoreG, ~ctxF, ~ctxG, ~lower, ~capF, ~capG, ~capIncl, ~incl, rest, state,
          A.le_trans(1n+lower, Nat.min(headF, tailF), tailF, passing, A.min_le_r(headF, tailF))))

# A passing guarded rating transfers across scores: failed placements score
# zero and are absurd above the positive threshold; live placements delegate
# to the successor obligation.

def threshold_legal(+valid: Bool, +lower: Nat,
  evalF: Unit -> Nat, evalG: Unit -> Nat,
  step: V.AtLeast(1n+lower, evalF(Unit{})) -> V.AtLeast(1n+lower, evalG(Unit{})),
  passing: V.AtLeast(1n+lower, V.legal_rating(valid, evalF))) ->
  V.AtLeast(1n+lower, V.legal_rating(valid, evalG)):
  match valid:
    case False{}: Empty.absurd(V.AtLeast(1n+lower, V.legal_rating(False{}, evalG)), A.false_true(passing))
    case True{}: step(passing)

# A passing outcome rating transfers across scores: losing outcomes are absurd
# above the threshold; a played outcome checks every legal next draw.

def threshold_rating(~DF: Data, ~scoreF: DF -> G.Turn -> Nat, ~DG: Data, ~scoreG: DG -> G.Turn -> Nat,
  ~ctxF: DF, ~ctxG: DG, ~lower: Nat, ~capF: Nat, ~capG: Nat,
  ~capIncl: V.AtLeast(1n+lower, capF) -> V.AtLeast(1n+lower, capG),
  ~incl: @+turn: G.Turn -> V.AtLeast(1n+lower, scoreF(ctxF, turn)) -> V.AtLeast(1n+lower, scoreG(ctxG, turn)),
  +outcome: G.Outcome,
  passing: V.AtLeast(1n+lower, V.rating(~DF, ~scoreF, ctxF, capF, outcome))) ->
  V.AtLeast(1n+lower, V.rating(~DG, ~scoreG, ctxG, capG, outcome)):
  match outcome:
    case G.Invalid{}: Empty.absurd(V.AtLeast(1n+lower, V.rating(~DG, ~scoreG, ctxG, capG, G.Invalid{})), A.false_true(passing))
    case G.TopOut{}: Empty.absurd(V.AtLeast(1n+lower, V.rating(~DG, ~scoreG, ctxG, capG, G.TopOut{})), A.false_true(passing))
    case G.Played{+next, lines}:
      threshold_legal(P.node_valid(next), lower,
        unit => V.floor(~DF, ~scoreF, ctxF, capF, G.pieces(), next),
        unit => V.floor(~DG, ~scoreG, ctxG, capG, G.pieces(), next),
        ok => threshold_floor(~DF, ~scoreF, ~DG, ~scoreG, ~ctxF, ~ctxG, ~lower, ~capF, ~capG, ~capIncl, ~incl, G.pieces(), next, ok),
        passing)

# Branch elimination for a passing best: the case split on which maximum
# branch passes. Takes the tail transfer as a function argument, mirroring
# best_choice in Proofs/Value.bend.

def threshold_best_pick(~DF: Data, ~scoreF: DF -> G.Turn -> Nat, ~DG: Data, ~scoreG: DG -> G.Turn -> Nat,
  ~ctxF: DF, ~ctxG: DG, ~lower: Nat, ~capF: Nat, ~capG: Nat,
  ~capIncl: V.AtLeast(1n+lower, capF) -> V.AtLeast(1n+lower, capG),
  ~incl: @+turn: G.Turn -> V.AtLeast(1n+lower, scoreF(ctxF, turn)) -> V.AtLeast(1n+lower, scoreG(ctxG, turn)),
  +move: P.AtlasMove, +rest: +List<P.AtlasMove>, +turn: G.Turn,
  pick: Either<&2, &2,
    V.AtLeast(1n+lower, V.rating(~DF, ~scoreF, ctxF, capF, P.play_move(turn, move))),
    V.AtLeast(1n+lower, V.best(~DF, ~scoreF, ctxF, capF, rest, turn))>,
  tail: V.AtLeast(1n+lower, V.best(~DF, ~scoreF, ctxF, capF, rest, turn)) ->
    V.AtLeast(1n+lower, V.best(~DG, ~scoreG, ctxG, capG, rest, turn))) ->
  V.AtLeast(1n+lower, V.best(~DG, ~scoreG, ctxG, capG, Con{move, rest}, turn)):
  match pick:
    case Inl{first}:
      +outcome = P.play_move(turn, move)
      +headG = V.rating(~DG, ~scoreG, ctxG, capG, outcome)
      +tailG = V.best(~DG, ~scoreG, ctxG, capG, rest, turn)
      +carry = threshold_rating(~DF, ~scoreF, ~DG, ~scoreG, ~ctxF, ~ctxG, ~lower, ~capF, ~capG, ~capIncl, ~incl, outcome, first)
      %Equal.sym(Bool, Nat.is_le(1n+lower, Nat.max(headG, tailG)),
        Bool.or(Nat.is_le(1n+lower, headG), Nat.is_le(1n+lower, tailG)), VP.max_threshold(1n+lower, headG, tailG)) : {_ == True{} : Bool}
      VP.or_intro(Nat.is_le(1n+lower, headG), Nat.is_le(1n+lower, tailG), Inl{carry})
    case Inr{later}:
      +headG = V.rating(~DG, ~scoreG, ctxG, capG, P.play_move(turn, move))
      +tailG = V.best(~DG, ~scoreG, ctxG, capG, rest, turn)
      %Equal.sym(Bool, Nat.is_le(1n+lower, Nat.max(headG, tailG)),
        Bool.or(Nat.is_le(1n+lower, headG), Nat.is_le(1n+lower, tailG)), VP.max_threshold(1n+lower, headG, tailG)) : {_ == True{} : Bool}
      VP.or_intro(Nat.is_le(1n+lower, headG), Nat.is_le(1n+lower, tailG), Inr{tail(later)})

# A passing best transfers across scores: a passing maximum supplies one
# passing branch, which transfers by induction on the move list.

def threshold_best(~DF: Data, ~scoreF: DF -> G.Turn -> Nat, ~DG: Data, ~scoreG: DG -> G.Turn -> Nat,
  ~ctxF: DF, ~ctxG: DG, ~lower: Nat, ~capF: Nat, ~capG: Nat,
  ~capIncl: V.AtLeast(1n+lower, capF) -> V.AtLeast(1n+lower, capG),
  ~incl: @+turn: G.Turn -> V.AtLeast(1n+lower, scoreF(ctxF, turn)) -> V.AtLeast(1n+lower, scoreG(ctxG, turn)),
  +moves: +List<P.AtlasMove>, +turn: G.Turn,
  passing: V.AtLeast(1n+lower, V.best(~DF, ~scoreF, ctxF, capF, moves, turn))) ->
  V.AtLeast(1n+lower, V.best(~DG, ~scoreG, ctxG, capG, moves, turn)):
  match moves:
    case Nil{}: Empty.absurd(V.AtLeast(1n+lower, V.best(~DG, ~scoreG, ctxG, capG, Nil{}, turn)), A.false_true(passing))
    case Con{+move, +rest}:
      +outcome = P.play_move(turn, move)
      +headF = V.rating(~DF, ~scoreF, ctxF, capF, outcome)
      +tailF = V.best(~DF, ~scoreF, ctxF, capF, rest, turn)
      +either = Equal.trans(Bool, Bool.or(Nat.is_le(1n+lower, headF), Nat.is_le(1n+lower, tailF)),
        Nat.is_le(1n+lower, Nat.max(headF, tailF)), True{},
        Equal.sym(Bool, Nat.is_le(1n+lower, Nat.max(headF, tailF)),
          Bool.or(Nat.is_le(1n+lower, headF), Nat.is_le(1n+lower, tailF)), VP.max_threshold(1n+lower, headF, tailF)), passing)
      threshold_best_pick(~DF, ~scoreF, ~DG, ~scoreG, ~ctxF, ~ctxG, ~lower, ~capF, ~capG, ~capIncl, ~incl, move, rest, turn,
        VP.or_pick(Nat.is_le(1n+lower, headF), Nat.is_le(1n+lower, tailF), either),
        later => threshold_best(~DF, ~scoreF, ~DG, ~scoreG, ~ctxF, ~ctxG, ~lower, ~capF, ~capG, ~capIncl, ~incl, rest, turn, later))

# A passing continuation transfers across scores: unfold the current piece to
# its placement representatives and apply the best monotonicity.

def threshold_continuation(~DF: Data, ~scoreF: DF -> G.Turn -> Nat, ~DG: Data, ~scoreG: DG -> G.Turn -> Nat,
  ~ctxF: DF, ~ctxG: DG, ~lower: Nat, ~capF: Nat, ~capG: Nat,
  ~capIncl: V.AtLeast(1n+lower, capF) -> V.AtLeast(1n+lower, capG),
  ~incl: @+turn: G.Turn -> V.AtLeast(1n+lower, scoreF(ctxF, turn)) -> V.AtLeast(1n+lower, scoreG(ctxG, turn)),
  +turn: G.Turn,
  passing: V.AtLeast(1n+lower, V.continuation(~DF, ~scoreF, ctxF, capF, turn))) ->
  V.AtLeast(1n+lower, V.continuation(~DG, ~scoreG, ctxG, capG, turn)):
  match turn:
    case G.Turn{+board, +remaining, +piece}:
      +visible = {G.Turn{board, remaining, piece} : G.Turn}
      threshold_best(~DF, ~scoreF, ~DG, ~scoreG, ~ctxF, ~ctxG, ~lower, ~capF, ~capG, ~capIncl, ~incl, C.actions(piece), visible, passing)

# Threshold extensionality: mutual pointwise inclusion gives mutual transfer
# of passing continuations, so the continuation at a positive threshold depends
# only on the threshold superlevel set.

def threshold_continuation_ext(~DF: Data, ~scoreF: DF -> G.Turn -> Nat, ~DG: Data, ~scoreG: DG -> G.Turn -> Nat,
  ~ctxF: DF, ~ctxG: DG, ~lower: Nat, ~capF: Nat, ~capG: Nat,
  ~capFwd: V.AtLeast(1n+lower, capF) -> V.AtLeast(1n+lower, capG),
  ~capBwd: V.AtLeast(1n+lower, capG) -> V.AtLeast(1n+lower, capF),
  ~fwd: @+turn: G.Turn -> V.AtLeast(1n+lower, scoreF(ctxF, turn)) -> V.AtLeast(1n+lower, scoreG(ctxG, turn)),
  ~bwd: @+turn: G.Turn -> V.AtLeast(1n+lower, scoreG(ctxG, turn)) -> V.AtLeast(1n+lower, scoreF(ctxF, turn)),
  +turn: G.Turn) ->
  (V.AtLeast(1n+lower, V.continuation(~DF, ~scoreF, ctxF, capF, turn)) -> V.AtLeast(1n+lower, V.continuation(~DG, ~scoreG, ctxG, capG, turn))) &
  (V.AtLeast(1n+lower, V.continuation(~DG, ~scoreG, ctxG, capG, turn)) -> V.AtLeast(1n+lower, V.continuation(~DF, ~scoreF, ctxF, capF, turn))):
  (pass => threshold_continuation(~DF, ~scoreF, ~DG, ~scoreG, ~ctxF, ~ctxG, ~lower, ~capF, ~capG, ~capFwd, ~fwd, turn, pass),
   pass => threshold_continuation(~DG, ~scoreG, ~DF, ~scoreF, ~ctxG, ~ctxF, ~lower, ~capG, ~capF, ~capBwd, ~bwd, turn, pass))

# Public law bodies

def Laws.value_continuation_threshold_monotone(
  DF, scoreF, DG, scoreG, ctxF, ctxG, lower, capF, capG,
  cap_included, included, turn, passing):
  threshold_continuation(
    ~DF, ~scoreF, ~DG, ~scoreG, ~ctxF, ~ctxG, ~lower, ~capF, ~capG,
    ~cap_included, ~included, turn, passing)

def Laws.value_continuation_threshold_extensional(
  DF, scoreF, DG, scoreG, ctxF, ctxG, lower, capF, capG,
  cap_fwd, cap_bwd, fwd, bwd, turn):
  threshold_continuation_ext(
    ~DF, ~scoreF, ~DG, ~scoreG, ~ctxF, ~ctxG, ~lower, ~capF, ~capG,
    ~cap_fwd, ~cap_bwd, ~fwd, ~bwd, turn)
