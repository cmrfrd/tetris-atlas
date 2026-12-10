import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./PolicyEntry.bend as Entry
import ./PolicyShards.bend as Shards

type Cycle is Data:
  Cycle{first: +List<G.State>, replies: +List<Shards.Shard>, rest: Entry.Plan}

def start(cycle: Cycle) -> Entry.Plan:
  Cycle{first, replies, rest} = cycle
  Entry.Level{first, replies, rest}

def anchor(cycle: Cycle) -> +List<G.State>:
  Cycle{first, replies, rest} = cycle
  first

def length(plan: Entry.Plan) -> Nat:
  match plan:
    case Entry.Safe{}: 0n
    case Entry.Level{nodes, replies, rest}: 1n+length(rest)

def check(+cycle: Cycle) -> Bool:
  Entry.checked(start(cycle), anchor(cycle))

# The length condition names the period of this particular certificate.
# The cyclic soundness argument works for any positive number of layers.
def nonempty(anchor: +List<G.State>) -> Bool:
  match anchor:
    case Nil{}: False{}
    case Con{state, rest}: True{}

def check_35(+cycle: Cycle) -> Bool:
  Bool.and(nonempty(anchor(cycle)), Bool.and(Nat.is_eq(length(start(cycle)), 35n), check(cycle)))

def reset(plan: Entry.Plan, cycle: Cycle) -> Entry.Plan:
  match plan:
    case Entry.Safe{}: start(cycle)
    case Entry.Level{nodes, replies, rest}: Entry.Level{nodes, replies, rest}

def nonempty_plan(plan: Entry.Plan) -> Bool:
  match plan:
    case Entry.Safe{}: False{}
    case Entry.Level{nodes, replies, rest}: True{}

def advance(plan: Entry.Plan, state: G.State, piece: G.Piece) -> Maybe<&2, G.Outcome>:
  match plan:
    case Entry.Safe{}: None{}
    case Entry.Level{nodes, replies, rest}: Shards.advance(replies, state, piece)

def next(plan: Entry.Plan) -> Entry.Plan:
  match plan:
    case Entry.Safe{}: Entry.Safe{}
    case Entry.Level{nodes, replies, rest}: rest

def play(pieces: +List<G.Piece>, +cycle: Cycle, +plan: Entry.Plan, +state: G.State) -> Bool:
  match pieces:
    case Nil{}: True{}
    case Con{piece, rest}:
      P.resume(child => play(rest, cycle, next(reset(plan, cycle)), child),
        advance(reset(plan, cycle), state, piece))

def run(pieces: +List<G.Piece>, +cycle: Cycle, state: G.State) -> Bool:
  play(pieces, cycle, start(cycle), state)

def finish_entry(cycle: Cycle, arrival: Entry.Arrival) -> Bool:
  match arrival:
    case Entry.Reached{state, pieces}: run(pieces, cycle, state)
    case Entry.Waiting{}: True{}
    case Entry.RejectedDraw{state, piece}: True{}
    case Entry.FailedMove{}: False{}

def run_with_entry(pieces: +List<G.Piece>, cycle: Cycle, plan: Entry.Plan, state: G.State) -> Bool:
  finish_entry(cycle, Entry.enter(plan, pieces)(state))
