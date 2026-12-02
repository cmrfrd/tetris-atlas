import Base
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRowSweepBoardAlignmentLaws.bend as Align
import ./CodecRowSweepBoardReplayLaws.bend as Board
import ./CodecRowSweepCompletedLaws.bend as Completed
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepRowPlaneLaws.bend as Plane
import ./CodecRowSweepTraceLaws.bend as Trace

# 356. Full replay geometry from the native completed-column prefix

def from_masks(cap: Nat,quota: Nat,ones: U32,zeros: U32,packed: Charge.PackedColumns) -> Trace.Context:
  Charge.PackedColumns{full,occupied,_} = packed
  Trace.Context{cap,quota,ones,zeros,full,occupied}

def prefix_context(+height: Nat,done: +List<Word(height)>,cap: Nat,quota: Nat,ones: U32,zeros: U32) -> Trace.Context:
  from_masks(cap,quota,ones,zeros,Columns.masks(height,done,Columns.seed(height),0))

# Guarantees: the completed native prefix fold supplies the exact context for the closed columns of the physical board.
# Why it matters: the closed-prefix geometry premise follows from the same column fold used by the live cursor.
law codec_row_sweep_prefix_context:
  for +height: Nat
  for +done: +List<Word(height)>
  for +cap: Nat
  for +quota: Nat
  for +ones: U32
  for +zeros: U32
  -width = List.length(&2,Word(height),done)
  -closed = Grid.transpose(width,height,Completed.columns(height,done))
  {prefix_context(height,done,cap,quota,ones,zeros) == Align.context(height,width,closed,cap,quota,ones,zeros) : Trace.Context}

# Guarantees: the native replay from the completed-column prefix context applies the catalog row rule to the assembled board.
# Why it matters: geometry correspondence holds through the entire replay of a pending rectangle with that prefix.
law codec_row_sweep_prefix_geometry:
  for +height: Nat
  for +n: Nat
  for +done: +List<Word(height)>
  for +pending: Grid.Grid(height,1n+n)
  for +cap: Nat
  for +quota: Nat
  for +ones: U32
  for +zeros: U32
  for +fits: {Nat.is_le(height,32n) == True{} : Bool}
  -width = List.length(&2,Word(height),done)
  -closed = Grid.transpose(width,height,Completed.columns(height,done))
  -joined = Plane.join_rows(height,width,1n+n,closed,pending)
  -geometry = Align.catalog_gate(height,Nat.add(width,1n+n),joined)
  -ctx = prefix_context(height,done,cap,quota,ones,zeros)
  {Replay.replay(n,ctx,Grid.row_words(height,1n+n,pending),0n) ==
    Board.require_geometry(n,geometry,Replay.replay_checks(height,n,pending,ctx,0n)) : Maybe<&2,History.Partial<n>>}
