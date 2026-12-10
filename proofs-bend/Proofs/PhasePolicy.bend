import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/PhasePolicy.bend as C
import ../Tetris/PolicyEntry.bend as Entry
import ../Tetris/PolicyShards.bend as Shards
import ../Tetris/ReflectionPolicy.bend as R
import ./PhasePolicyLaws.bend as Laws
import ./PolicyEntry.bend as EntryProof
import ./PolicyShards.bend as ShardProof
import ./ReflectionPolicy.bend as ReflectionProof
import ./Equality.bend as E
import ./Arithmetic.bend as Arithmetic

def anchor_start(+cycle: C.Cycle) ->
  {Entry.start(C.start(cycle), C.anchor(cycle)) == C.anchor(cycle) : +List<G.State>}:
  match cycle:
    case C.Cycle{first, replies, rest}: {==}

def reset_check(+plan: Entry.Plan, +cycle: C.Cycle,
  current: {Entry.checked(plan, C.anchor(cycle)) == True{} : Bool},
  cycle_ok: {C.check(cycle) == True{} : Bool}) ->
  {Entry.checked(C.reset(plan, cycle), C.anchor(cycle)) == True{} : Bool}:
  match plan:
    case Entry.Safe{}: cycle_ok
    case Entry.Level{nodes, replies, rest}: current

def reset_member(+plan: Entry.Plan, +cycle: C.Cycle, +state: G.State,
  member: {R.orbit_member(state, Entry.start(plan, C.anchor(cycle))) == True{} : Bool}) ->
  {R.orbit_member(state, Entry.start(C.reset(plan, cycle), C.anchor(cycle))) == True{} : Bool}:
  match plan:
    case Entry.Safe{}:
      Equal.trans(Bool, R.orbit_member(state, Entry.start(C.start(cycle), C.anchor(cycle))),
        R.orbit_member(state, C.anchor(cycle)), True{},
        Equal.cong(+List<G.State>, Bool, nodes => R.orbit_member(state, nodes),
          Entry.start(C.start(cycle), C.anchor(cycle)), C.anchor(cycle), anchor_start(cycle)), member)
    case Entry.Level{nodes, replies, rest}: member

def advance_checked(+plan: Entry.Plan, +cycle: C.Cycle, +state: G.State, +piece: G.Piece,
  +checked: {Entry.checked(plan, C.anchor(cycle)) == True{} : Bool},
  member: {R.orbit_member(state, Entry.start(plan, C.anchor(cycle))) == True{} : Bool}) ->
  R.OrbitContinuation(Entry.start(C.next(plan), C.anchor(cycle)), C.advance(plan, state, piece)):
  match plan:
    case Entry.Safe{}: Unit{}
    case Entry.Level{+nodes, +replies, +rest}:
      +target = Entry.start(rest, C.anchor(cycle))
      +coverage = Shards.check_coverage(nodes, replies)
      +local = Shards.check_shards(replies, target)
      +later = Entry.checked(rest, C.anchor(cycle))
      ShardProof.advance_covered(replies, target, state, piece,
        E.and_left(local, later, E.and_right(coverage, Bool.and(local, later), checked)),
        ShardProof.covered_orbit_with(replies, nodes, state, P.member(state, nodes),
          E.and_left(coverage, Bool.and(local, later), checked), {==}, member))

def next_checked(+plan: Entry.Plan, +cycle: C.Cycle, checked: {Entry.checked(plan, C.anchor(cycle)) == True{} : Bool}) ->
  {Entry.checked(C.next(plan), C.anchor(cycle)) == True{} : Bool}:
  match plan:
    case Entry.Safe{}: {==}
    case Entry.Level{nodes, +replies, +rest}:
      +local = Shards.check_shards(replies, Entry.start(rest, C.anchor(cycle)))
      +later = Entry.checked(rest, C.anchor(cycle))
      E.and_right(local, later, E.and_right(Shards.check_coverage(nodes, replies), Bool.and(local, later), checked))

def prefix(+pieces: +List<G.Piece>, +cycle: C.Cycle, +plan: Entry.Plan, +state: G.State,
  +cycle_ok: {C.check(cycle) == True{} : Bool}, current: {Entry.checked(plan, C.anchor(cycle)) == True{} : Bool},
  member: {R.orbit_member(state, Entry.start(plan, C.anchor(cycle))) == True{} : Bool}) ->
  {C.play(pieces, cycle, plan, state) == True{} : Bool}:
  match pieces:
    case Nil{}: {==}
    case Con{+piece, +rest}:
      +active = C.reset(plan, cycle)
      +after = C.next(active)
      +active_ok = reset_check(plan, cycle, current, cycle_ok)
      ReflectionProof.resume_closed(Entry.start(after, C.anchor(cycle)), C.advance(active, state, piece),
        child => C.play(rest, cycle, after, child),
        child => included => prefix(rest, cycle, after, child, cycle_ok, next_checked(active, cycle, active_ok), included),
        advance_checked(active, cycle, state, piece, active_ok, reset_member(plan, cycle, state, member)))

def Laws.phase_policy_prefix(cycle, state, pieces, checked, member):
  prefix(pieces, cycle, C.start(cycle), state, checked, checked, reset_member(Entry.Safe{}, cycle, state, member))

def unwrap_35(+cycle: C.Cycle, checked: {C.check_35(cycle) == True{} : Bool}) ->
  {C.check(cycle) == True{} : Bool}:
  +length_ok = Nat.is_eq(C.length(C.start(cycle)), 35n)
  +closed = C.check(cycle)
  E.and_right(length_ok, closed, E.and_right(C.nonempty(C.anchor(cycle)), Bool.and(length_ok, closed), checked))

def Laws.phase_policy_from_init(cycle, pieces, checked, member):
  Laws.phase_policy_prefix(cycle, G.init(), pieces,
    unwrap_35(cycle, checked), member)

def entry_then_cycle(+cycle: C.Cycle, arrival: Entry.Arrival, +enough: Bool,
  checked: {C.check(cycle) == True{} : Bool}, entered: Entry.Entered(C.anchor(cycle), enough, arrival)) ->
  {C.finish_entry(cycle, arrival) == True{} : Bool}:
  match arrival:
    case Entry.Reached{state, pieces}: Laws.phase_policy_prefix(cycle, state, pieces, checked, entered)
    case Entry.Waiting{}: {==}
    case Entry.RejectedDraw{state, piece}: {==}
    case Entry.FailedMove{}: Empty.absurd({False{} == True{} : Bool}, entered)

def Laws.phase_policy_with_entry(cycle, plan, pieces, checked, entry, member):
  entry_then_cycle(cycle, Entry.enter(plan, pieces)(G.init()), Entry.enough(plan, pieces),
    unwrap_35(cycle, checked),
    EntryProof.enter_checked(plan, pieces, C.anchor(cycle), G.init(), entry, member))


def active_presence(plan: Entry.Plan, +state: G.State, +piece: G.Piece, ready: {C.nonempty_plan(plan) == True{} : Bool}) ->
  {Shards.has_step(C.advance(plan, state, piece)) == Shards.has_draw(G.draw(state, piece)) : Bool}:
  match plan:
    case Entry.Safe{}:
      Empty.absurd({False{} == Shards.has_draw(G.draw(state, piece)) : Bool}, Arithmetic.false_true(ready))
    case Entry.Level{nodes, replies, rest}: ShardProof.advance_presence(replies, state, piece)

def start_ready(cycle: C.Cycle) -> {C.nonempty_plan(C.start(cycle)) == True{} : Bool}:
  match cycle:
    case C.Cycle{nodes, replies, rest}: {==}

def reset_ready(plan: Entry.Plan, cycle: C.Cycle) -> {C.nonempty_plan(C.reset(plan, cycle)) == True{} : Bool}:
  match plan:
    case Entry.Safe{}: start_ready(cycle)
    case Entry.Level{nodes, replies, rest}: {==}

def Laws.phase_draw_presence(cycle, plan, state, piece):
  active_presence(C.reset(plan, cycle), state, piece, reset_ready(plan, cycle))
