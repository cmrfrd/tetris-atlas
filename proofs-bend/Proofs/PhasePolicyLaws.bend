import Base
import ../Tetris/Game.bend as G
import ../Tetris/PhasePolicy.bend as C
import ../Tetris/PolicyEntry.bend as Entry
import ../Tetris/ReflectionPolicy.bend as R
import ../Tetris/PolicyShards.bend as Shards

# 17. Markov state and positional safety

# Guarantees: verified cyclic handoffs preserve online play for every finite draw prefix.
law phase_policy_prefix:
  for +cycle: C.Cycle
  for +state: G.State
  for pieces: +List<G.Piece>
  for +checked: {C.check(cycle) == True{} : Bool}
  for member: {R.orbit_member(state, C.anchor(cycle)) == True{} : Bool}
  {C.run(pieces, cycle, state) == True{} : Bool}

# Guarantees: a checked 35-layer certificate whose anchor includes the empty game survives every finite legal draw prefix from init.
law phase_policy_from_init:
  for +cycle: C.Cycle
  for pieces: +List<G.Piece>
  for checked: {C.check_35(cycle) == True{} : Bool}
  for member: {R.orbit_member(G.init(), C.anchor(cycle)) == True{} : Bool}
  {C.run(pieces, cycle, G.init()) == True{} : Bool}

# Guarantees: a cyclic certificate and a checked entry plan establish survival from the actual empty game.
# Why it matters: the anchor need not contain the empty board when there is a universal online handoff into it.
law phase_policy_with_entry:
  for +cycle: C.Cycle
  for +plan: Entry.Plan
  for +pieces: +List<G.Piece>
  for checked: {C.check_35(cycle) == True{} : Bool}
  for entry: {Entry.checked(plan, C.anchor(cycle)) == True{} : Bool}
  for member: {R.orbit_member(G.init(), Entry.start(plan, C.anchor(cycle))) == True{} : Bool}
  {C.run_with_entry(pieces, cycle, plan, G.init()) == True{} : Bool}


# Guarantees: the cycle dispatcher supplies a step for every legal reveal, even at wraparound.
# Why it matters: a legal reveal cannot be vacuously accepted as a missing draw.
law phase_draw_presence:
  for +cycle: C.Cycle
  for +plan: Entry.Plan
  for +state: G.State
  for +piece: G.Piece
  {Shards.has_step(C.advance(C.reset(plan, cycle), state, piece)) == Shards.has_draw(G.draw(state, piece)) : Bool}
