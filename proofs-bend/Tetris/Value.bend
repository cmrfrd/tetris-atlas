# A score sees the complete visible turn. One move must preserve the threshold
# against every legal next draw. Zero represents a failed placement.
import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./Predecessor.bend as C

def Mark(bit: Bool) -> Nat:
  match bit:
    case False{}: 0n
    case True{}: 1n

def AtLeast(-level: Nat, -value: Nat) -> Data:
  {Nat.is_le(level, value) == True{} : Bool}

def draw_rating(~A: Data, ~score: A -> G.Turn -> Nat, context: A, cap: Nat, drawn: Maybe<&2, G.Turn>) -> Nat:
  match drawn:
    case None{}: cap
    case Some{turn}: score(context, turn)

# The cap supplies the identity for unavailable draws and bounds the result.
def floor(~A: Data, ~score: A -> G.Turn -> Nat, +context: A, +cap: Nat, pieces: +List<G.Piece>, +state: G.State) -> Nat:
  match pieces:
    case Nil{}: cap
    case Con{piece, rest}:
      Nat.min(draw_rating(~A, ~score, context, cap, G.draw(state, piece)),
        floor(~A, ~score, context, cap, rest, state))

def legal_rating(valid: Bool, score: Unit -> Nat) -> Nat:
  match valid:
    case False{}: 0n
    case True{}: score(Unit{})

def rating(~A: Data, ~score: A -> G.Turn -> Nat, context: A, cap: Nat, outcome: G.Outcome) -> Nat:
  match outcome:
    case G.Invalid{}: 0n
    case G.TopOut{}: 0n
    case G.Played{+next, lines}:
      legal_rating(P.node_valid(next), unit => floor(~A, ~score, context, cap, G.pieces(), next))

def best(~A: Data, ~score: A -> G.Turn -> Nat, +context: A, +cap: Nat, moves: +List<P.AtlasMove>, +turn: G.Turn) -> Nat:
  match moves:
    case Nil{}: 0n
    case Con{move, rest}:
      Nat.max(rating(~A, ~score, context, cap, P.play_move(turn, move)),
        best(~A, ~score, context, cap, rest, turn))

def continuation(~A: Data, ~score: A -> G.Turn -> Nat, context: A, cap: Nat, +turn: G.Turn) -> Nat:
  G.Turn{board, remaining, piece} = turn
  best(~A, ~score, context, cap, C.actions(piece), turn)

# Return the first preserving action in the canonical order. The fallback is
# invalid, and the selector's soundness proof excludes it above the threshold.
def select(~A: Data, ~score: A -> G.Turn -> Nat, +context: A, +level: Nat, moves: +List<P.AtlasMove>, +turn: G.Turn) -> P.AtlasMove:
  match moves:
    case Nil{}: P.AtlasMove{G.R0{}, 10n}
    case Con{+move, rest}:
      P.choose_if(move, unit => select(~A, ~score, context, level, rest, turn),
        Nat.is_le(level, rating(~A, ~score, context, level, P.play_move(turn, move))))

def choose_scored(~A: Data, ~score: A -> G.Turn -> Nat, context: A, level: Nat, +turn: G.Turn) -> P.AtlasMove:
  G.Turn{board, remaining, piece} = turn
  select(~A, ~score, context, level, C.actions(piece), turn)

def DrawOK(-value: G.Turn -> Nat, +level: Nat, drawn: Maybe<&2, G.Turn>) -> Data:
  match drawn:
    case None{}: Unit
    case Some{turn}: AtLeast(level, value(turn))

def FloorOK(-value: G.Turn -> Nat, +level: Nat, pieces: +List<G.Piece>, +state: G.State) -> Data:
  match pieces:
    case Nil{}: Unit
    case Con{piece, rest}:
      Sigma<&2, &2, DrawOK(value, level, G.draw(state, piece)), _ => FloorOK(value, level, rest, state)>

def OutcomeOK(-value: G.Turn -> Nat, +level: Nat, outcome: G.Outcome) -> Data:
  match outcome:
    case G.Invalid{}: Empty
    case G.TopOut{}: Empty
    case G.Played{+next, lines}:
      Sigma<&2, &2, {P.node_valid(next) == True{} : Bool}, _ => FloorOK(value, level, G.pieces(), next)>

def HasPreservingMove(-value: G.Turn -> Nat, +level: Nat, moves: +List<P.AtlasMove>, +turn: G.Turn) -> Data:
  match moves:
    case Nil{}: Empty
    case Con{move, rest}:
      Either<&2, &2, OutcomeOK(value, level, P.play_move(turn, move)),
        HasPreservingMove(value, level, rest, turn)>

def region(-value: G.Turn -> Nat, +level: Nat, +state: G.State) -> Type:
  P.Admitted(state) & FloorOK(value, level, G.pieces(), state)

type Atlas is Data:
  Atlas{policy: +List<P.AtlasRule>, nodes: +List<G.State>}

def atlas_score(+policy: +List<P.AtlasRule>, nodes: +List<G.State>, turn: G.Turn) -> Nat:
  Mark(P.good_outcome(nodes, P.respond(policy, turn)))

def score_atlas(atlas: Atlas, turn: G.Turn) -> Nat:
  Atlas{policy, nodes} = atlas
  atlas_score(policy, nodes, turn)

def exact_turn(turn: G.Turn, key: G.Turn) -> Nat:
  Mark(P.turn_same(turn, key))

# A finite disjunction of exact visible-turn indicators, with max as OR.
def indicators(keys: +List<G.Turn>, +turn: G.Turn) -> Nat:
  match keys:
    case Nil{}: 0n
    case Con{key, rest}: Nat.max(exact_turn(turn, key), indicators(rest, turn))

# The checker can specialize these functions to any pure visible-turn policy.
def step(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, context: D, drawn: Maybe<&2, G.Turn>) -> Maybe<&2, G.Outcome>:
  match drawn:
    case None{}: None{}
    case Some{+turn}: Some{P.play_move(turn, choose(context, turn))}

def run(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +context: D, pieces: +List<G.Piece>) -> G.State -> Bool:
  match pieces:
    case Nil{}: state => True{}
    case Con{+piece, +rest}:
      state => P.resume(run(~D, ~choose, context, rest), step(~D, ~choose, context, G.draw(state, piece)))

def SafeOutcome(-value: G.Turn -> Nat, +level: Nat, outcome: G.Outcome) -> Type:
  match outcome:
    case G.Invalid{}: Empty
    case G.TopOut{}: Empty
    case G.Played{next, lines}: region(value, level, next)

def SafeStep(-value: G.Turn -> Nat, +level: Nat, step: Maybe<&2, G.Outcome>) -> Type:
  match step:
    case None{}: Unit
    case Some{outcome}: SafeOutcome(value, level, outcome)

def choose_atlas(atlas: Atlas, turn: G.Turn) -> P.AtlasMove:
  Atlas{policy, nodes} = atlas
  P.choose(policy, turn)

def Checked(atlas: Atlas) -> Data:
  Atlas{policy, nodes} = atlas
  {P.closed_check(policy, nodes) == True{} : Bool}

def atlas_nodes(atlas: Atlas) -> +List<G.State>:
  Atlas{policy, nodes} = atlas
  nodes

def bit_union(+a: Nat, +b: Nat) -> Nat:
  Nat.sub(Nat.add(a, b), Nat.mul(a, b))

# Each element is the rank at the next completed turn, still outside the target.
def Drops(+previous: Nat, ranks: +List<Nat>) -> Data:
  match ranks:
    case Nil{}: Unit
    case Con{next, rest}:
      Sigma<&2, &2, {Nat.is_lt(next, previous) == True{} : Bool}, _ => Drops(next, rest)>

def rank_steps(ranks: +List<Nat>) -> Nat:
  match ranks:
    case Nil{}: 0n
    case Con{next, rest}: 1n+rank_steps(rest)

# The support is the score data. The move is derived from the score at runtime.
def Keys() -> Data:
  +List<G.Turn>

def keys_union(+left: Keys(), +right: Keys()) -> Keys():
  List.append(&2, G.Turn, left, right)

def score_keys(keys: Keys(), turn: G.Turn) -> Nat:
  indicators(keys, turn)

def choose_key(keys: Keys(), turn: G.Turn) -> P.AtlasMove:
  choose_scored(~Keys(), ~score_keys, keys, 1n, turn)

def check_keys(~D: Data, ~accept: D -> G.Turn -> Bool, +context: D, todo: Keys()) -> Bool:
  match todo:
    case Nil{}: True{}
    case Con{head, rest}: Bool.and(accept(context, head), check_keys(~D, ~accept, context, rest))

def key_can_continue(keys: Keys(), turn: G.Turn) -> Bool:
  Nat.is_le(1n, continuation(~Keys(), ~score_keys, keys, 1n, turn))

def keys_closed(keys: Keys(), todo: Keys()) -> Bool:
  check_keys(~Keys(), ~key_can_continue, keys, todo)

def keys_entry(keys: Keys()) -> Bool:
  Nat.is_le(1n, floor(~Keys(), ~score_keys, keys, 1n, G.pieces(), G.init()))
