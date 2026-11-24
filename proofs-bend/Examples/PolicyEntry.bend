import Base
import ../Tetris/Game.bend as Game
import ../Tetris/PolicyEntry.bend as Entry
import ./PolicyShards.bend as Fixtures

def entry() -> Entry.Plan:
  Entry.Level{[Fixtures.start()], [Fixtures.source_shard()], Entry.Safe{}}

law entry_level_can_reach_another_orbit:
  {Entry.checked(entry(), [Fixtures.target()]) == True{} : Bool}
def entry_level_can_reach_another_orbit():
  {==}

law entry_leaves_unused_draws:
  {Entry.enter(entry(), [Game.O{}, Game.T{}])(Fixtures.start()) ==
    Entry.Reached{Fixtures.target(), [Game.T{}]} : Entry.Arrival}
def entry_leaves_unused_draws():
  {==}

law entry_waits_for_a_draw:
  {(Entry.enough(entry(), []), Entry.enter(entry(), [])(Fixtures.start())) ==
    (False{}, Entry.Waiting{}) : Bool & Entry.Arrival}
def entry_waits_for_a_draw():
  {==}

law entry_rejects_an_actual_absent_draw:
  {Entry.enter(entry(), [Game.T{}])(Fixtures.start()) ==
    Entry.RejectedDraw{Fixtures.start(), Game.T{}} : Entry.Arrival}
def entry_rejects_an_actual_absent_draw():
  {==}

law entry_rejects_missing_target:
  {Entry.checked(entry(), []) == False{} : Bool}
def entry_rejects_missing_target():
  {==}

law entry_rejects_unchecked_later_level:
  {Entry.checked(Entry.Level{[Fixtures.start()], [Fixtures.source_shard()],
    Entry.Level{[Fixtures.target()], [], Entry.Safe{}}}, [Fixtures.target()]) == False{} : Bool}
def entry_rejects_unchecked_later_level():
  {==}
