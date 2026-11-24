import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Tetris/PolicyEntry.bend as Entry
import ../Tetris/PolicyShards.bend as Shards
import ../Tetris/ReflectionPolicy.bend as Reflected
import ./Equality.bend as Equality
import ./PolicyShards.bend as ShardsProof

def after_checked(+state: Game.State, +piece: Game.Piece, +step: Maybe<&2, Game.Outcome>,
  +destination: +List<Game.State>, +safe: +List<Game.State>, +sufficient: Bool,
  resume: Game.State -> Entry.Arrival,
  present: {Shards.has_step(step) == Shards.has_draw(Game.draw(state, piece)) : Bool},
  valid: Reflected.OrbitContinuation(destination, step),
  onward: @next: Game.State -> {Reflected.orbit_member(next, destination) == True{} : Bool} ->
    Entry.Entered(safe, sufficient, resume(next))) ->
  Entry.Entered(safe, sufficient, Entry.after(state, piece, step, resume)):
  match step:
    case None{}: Equal.sym(Bool, False{}, Shards.has_draw(Game.draw(state, piece)), present)
    case Some{Game.Played{next, lines}}: onward(next, valid)
    case Some{Game.Invalid{}}: valid
    case Some{Game.TopOut{}}: valid

def enter_checked(+plan: Entry.Plan, +pieces: +List<Game.Piece>, +safe: +List<Game.State>, +state: Game.State,
  +checked: {Entry.checked(plan, safe) == True{} : Bool},
  member: {Reflected.orbit_member(state, Entry.start(plan, safe)) == True{} : Bool}) ->
  Entry.Entered(safe, Entry.enough(plan, pieces), Entry.enter(plan, pieces)(state)):
  match plan pieces:
    case Entry.Safe{} _: member
    case Entry.Level{nodes, shards, next} Nil{}: {==}
    case Entry.Level{+nodes, +shards, +next} Con{+piece, +rest}:
      +destination = Entry.start(next, safe)
      +coverage = Shards.check_coverage(nodes, shards)
      +replies = Shards.check_shards(shards, destination)
      +rest_ok = Entry.checked(next, safe)
      +local = Equality.and_right(coverage, Bool.and(replies, rest_ok), checked)
      +covered = ShardsProof.covered_orbit_with(shards, nodes, state, Policy.member(state, nodes),
        Equality.and_left(coverage, Bool.and(replies, rest_ok), checked), {==}, member)
      after_checked(state, piece, Shards.advance(shards, state, piece), destination, safe,
        Entry.enough(next, rest), Entry.enter(next, rest), ShardsProof.advance_presence(shards, state, piece),
        ShardsProof.advance_covered(shards, destination, state, piece, Equality.and_left(replies, rest_ok, local), covered),
        child => included => enter_checked(next, rest, safe, child, Equality.and_right(replies, rest_ok, local), included))

def survives_after(+result: Entry.Arrival, +safe: +List<Game.State>, +shards: +List<Shards.Shard>, sufficient: Bool,
  arrival: Entry.Entered(safe, sufficient, result),
  closed: {Shards.closed(shards, safe) == True{} : Bool}) ->
  {Entry.survives(result, shards) == True{} : Bool}:
  match result:
    case Entry.Reached{state, rest}: ShardsProof.run_closed(rest, shards, safe, state, closed, arrival)
    case Entry.Waiting{}: {==}
    case Entry.RejectedDraw{state, piece}: {==}
    case Entry.FailedMove{}: Empty.absurd({False{} == True{} : Bool}, arrival)

def survives_from_init(+plan: Entry.Plan, +pieces: +List<Game.Piece>, +safe: +List<Game.State>, +shards: +List<Shards.Shard>,
  checked: {Entry.checked(plan, safe) == True{} : Bool},
  member: {Reflected.orbit_member(Game.init(), Entry.start(plan, safe)) == True{} : Bool},
  closed: {Shards.closed(shards, safe) == True{} : Bool}) ->
  {Entry.survives(Entry.enter(plan, pieces)(Game.init()), shards) == True{} : Bool}:
  survives_after(Entry.enter(plan, pieces)(Game.init()), safe, shards, Entry.enough(plan, pieces),
    enter_checked(plan, pieces, safe, Game.init(), checked, member), closed)
