import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecFreeHistoryCopiesLaws.bend as Copies
import ./CodecFreeReplayLaws.bend as Replay
import ./CodecRowSweepReplayLaws.bend as Tracked

# 385. Physical geometry of the untracked replay gate

def with_above(+n: Nat,+options: Free.Row,+fill: Bool,cells: Word(n),+pending_above: Bool) -> Bool:
  match options:
    case Free.Row{+zero,+one,+full,+occupied,+above}:
      Bool.and(Tracked.allowed(options,fill),
        Free.allows_row(1n+n,Cells.count(1n+n,WCon{fill,cells}),full,occupied,Bool.or(above,pending_above)))

def occupied_before(options: Free.Row,pending_above: Bool) -> Bool:
  Free.Row{_,_,_,_,above} = options
  Bool.or(above,pending_above)

# Guarantees: the physical row gate used by tracked replay splits into the started-row gate and the legal leading-zero choice.
# Why it matters: the unrestricted replay can reuse the tracked geometry theorem once its phase agrees with physical occupancy above.
law codec_free_replay_geometry_gate:
  for +n: Nat
  for +options: Free.Row
  for +fill: Bool
  for +cells: Word(n)
  for +pending_above: Bool
  {with_above(n,options,fill,cells,pending_above) ==
    Bool.or(Copies.started_test(n,options,fill,cells),
      Bool.and(Bool.not(occupied_before(options,pending_above)),Replay.keep_zero(n,options,WCon{fill,cells}))) : Bool}

def Phase(+options: Free.Row,+pending_above: Bool,+prior: Replay.Status) -> Type:
  @_:{Replay.mass(prior) == 1n : Nat} -> {Replay.leading(prior) == Bool.not(occupied_before(options,pending_above)) : Bool}

# Guarantees: a live, phase-aligned replay accepts the next physical row exactly when tracked geometry and the fixed-cell gate accept it.
# Why it matters: the leading-empty flag becomes the only geometric invariant needed to compare the two replays.
law codec_free_replay_aligned_step:
  for +n: Nat
  for +quota: Nat
  for +options: Free.Row
  for +fill: Bool
  for +cells: Word(n)
  for +pending_above: Bool
  for +prior: Replay.Status
  for aligned: Phase(options,pending_above,prior)
  {Replay.mass(Replay.row_step(n,quota,options,fill,cells,prior)) ==
    Bool.pick(Nat,with_above(n,options,fill,cells,pending_above),Replay.mass(prior),0n) : Nat}
