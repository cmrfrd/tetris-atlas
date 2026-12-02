import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRowSweepBoardAlignmentLaws.bend as Align
import ./CodecRowSweepCompletedLaws.bend as Completed
import ./CodecRowSweepDebitReplayLaws.bend as Debit
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepPrefixGeometryLaws.bend as Prefix
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepRowPlaneLaws.bend as Plane
import ./CodecRowSweepTraceLaws.bend as Trace

# 359. Catalog geometry and budget of prefix replay

def pending_holes(+height: Nat,+width: Nat,grid: Grid.Grid(height,width)) -> Nat:
  Bound.charged(Catalog.measure(Grid.native_columns(width,height,Grid.transpose(height,width,grid))))

def joined_geometry(+height: Nat,+n: Nat,+done: +List<Word(height)>,pending: Grid.Grid(height,1n+n)) -> Bool:
  +width = List.length(&2,Word(height),done)
  +closed = Grid.transpose(width,height,Completed.columns(height,done))
  Align.catalog_gate(height,Nat.add(width,1n+n),Plane.join_rows(height,width,1n+n,closed,pending))

def replay_succeeds(+n: Nat,ctx: Trace.Context,rows: +List<Word(1n+n)>) -> Bool:
  Maybe.is_some(&2,History.Partial<n>,Replay.replay(n,ctx,rows,0n))

# Guarantees: completed-prefix replay succeeds exactly when the full board passes the catalog row rule, the fixed cells agree with the supplied masks, and the pending rectangle passes the catalog hole cap.
# Why it matters: the replay's structural admission is expressed with physical counts and the fixed mask without running the row-sweep accumulator.
law codec_row_sweep_prefix_admission:
  for +height: Nat
  for +n: Nat
  for +done: +List<Word(height)>
  for +pending: Grid.Grid(height,1n+n)
  for +cap: Nat
  for +quota: Nat
  for +ones: U32
  for +zeros: U32
  for +fits: {Nat.is_le(height,32n) == True{} : Bool}
  -geometry = joined_geometry(height,n,done,pending)
  -ctx = Prefix.prefix_context(height,done,cap,quota,ones,zeros)
  -holes = pending_holes(height,1n+n,pending)
  {Maybe.is_some(&2,History.Partial<n>,Replay.replay(n,ctx,Grid.row_words(height,1n+n,pending),0n)) ==
    Bool.and(geometry,Bool.and(Replay.fixed_cells(height,n,pending,ctx,0n),Nat.is_le(holes,cap))) : Bool}
