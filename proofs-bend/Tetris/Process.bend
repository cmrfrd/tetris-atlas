# One checked turn as a Boolean relation. Each row is one legal draw; each
# column is a placement candidate. A bit marks a successful move into a target.
import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./Predecessor.bend as C
import ./History.bend as H
import ./Cells.bend as Cells

def reaches(~D: Data, ~target: D -> G.State -> Bool, context: D, outcome: G.Outcome) -> Bool:
  match outcome:
    case G.Played{next, lines}: target(context, next)
    case _: False{}

def replies(~D: Data, ~target: D -> G.State -> Bool, moves: +List<P.AtlasMove>,
  +context: D, +turn: G.Turn) -> +List<Bool>:
  match moves:
    case Nil{}: []
    case Con{move, rest}: Con{reaches(~D, ~target, context, P.play_move(turn, move)),
      replies(~D, ~target, rest, context, turn)}

def add_draw(~D: Data, ~target: D -> G.State -> Bool, context: D,
  drawn: Maybe<&2, G.Turn>, rows: +List<+List<Bool>>) -> +List<+List<Bool>>:
  match drawn:
    case None{}: rows
    case Some{turn}: Con{replies(~D, ~target, C.candidates(), context, turn), rows}

def table(~D: Data, ~target: D -> G.State -> Bool, pieces: +List<G.Piece>,
  +context: D, +state: G.State) -> +List<+List<Bool>>:
  match pieces:
    case Nil{}: []
    case Con{piece, rest}:
      add_draw(~D, ~target, context, G.draw(state, piece), table(~D, ~target, rest, context, state))

def some_reply(row: +List<Bool>) -> Bool:
  match row:
    case Nil{}: False{}
    case Con{hit, rest}: Bool.or(hit, some_reply(rest))

def all_replies_miss(row: +List<Bool>) -> Bool:
  match row:
    case Nil{}: True{}
    case Con{hit, rest}: Bool.and(Bool.not(hit), all_replies_miss(rest))

def can_stay(rows: +List<+List<Bool>>) -> Bool:
  match rows:
    case Nil{}: True{}
    case Con{row, rest}: Bool.and(some_reply(row), can_stay(rest))

def can_force_miss(rows: +List<+List<Bool>>) -> Bool:
  match rows:
    case Nil{}: False{}
    case Con{row, rest}: Bool.or(all_replies_miss(row), can_force_miss(rest))

# A turn expression retains successor states at its leaves. All branches
# are draw obligations and Any branches are alternative placement replies.
type Choice is Data:
  Known{value: Bool}
  Follow{state: G.State}
  All{left: Choice, right: Choice}
  Any{left: Choice, right: Choice}

def outcome_choice(outcome: G.Outcome) -> Choice:
  match outcome:
    case G.Played{next, lines}: Follow{next}
    case _: Known{False{}}

def reply_choices(moves: +List<P.AtlasMove>, +turn: G.Turn) -> Choice:
  match moves:
    case Nil{}: Known{False{}}
    case Con{move, rest}: Any{outcome_choice(P.play_move(turn, move)), reply_choices(rest, turn)}

def draw_choice(drawn: Maybe<&2, G.Turn>, tail: Choice) -> Choice:
  match drawn:
    case None{}: tail
    case Some{turn}: All{reply_choices(C.candidates(), turn), tail}

def draw_choices(pieces: +List<G.Piece>, +state: G.State) -> Choice:
  match pieces:
    case Nil{}: Known{True{}}
    case Con{piece, rest}: draw_choice(G.draw(state, piece), draw_choices(rest, state))

# S(0) is the admitted arena. Each new turn consumes one unit of horizon,
# and traversing an All or Any expression consumes only expression size.
def evaluate(+horizon: Nat, expression: Choice) -> Bool:
  match horizon expression:
    case _ Known{value}: value
    case 0n Follow{state}: P.node_valid(state)
    case 1n+rest Follow{+state}: Bool.and(P.node_valid(state), evaluate(rest, draw_choices(G.pieces(), state)))
    case +n All{left, right}: Bool.and(evaluate(n, left), evaluate(n, right))
    case +n Any{left, right}: Bool.or(evaluate(n, left), evaluate(n, right))

def survives(horizon: Nat, state: G.State) -> Bool:
  evaluate(horizon, Follow{state})

def defeats(horizon: Nat, +state: G.State) -> Bool:
  match horizon:
    case 0n: Bool.not(P.node_valid(state))
    case 1n+rest:
      Bool.or(Bool.not(P.node_valid(state)), can_force_miss(table(~Nat, ~survives, G.pieces(), rest, state)))

def in_family(nodes: +List<G.State>, state: G.State) -> Bool:
  P.member(state, nodes)

# Count automatic refills before accepted draws in a continuous bag trace.
def refills(records: +List<H.BagDraw>, start: U32) -> Nat:
  match records:
    case Nil{}: 0n
    case Con{H.BagDraw{piece, remaining}, rest}:
      Nat.add(Cells.weight(U32.is_zero(start)), refills(rest, remaining))
