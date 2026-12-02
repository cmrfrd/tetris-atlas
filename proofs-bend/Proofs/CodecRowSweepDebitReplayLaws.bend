import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepHoleGeometryLaws.bend as Holes
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepTraceLaws.bend as Trace

# 358. Exact physical hole accounting in replay

def Measured(+n: Nat,+marked: Word(1n+n),+holes: Nat,result: Maybe<&2,History.Partial<n>>) -> Data:
  match result:
    case None{}: Unit
    case Some{History.Partial{started,first,spent,_}}:
      Sigma<&2,&2,{WCon{first,started} == marked : Word(1n+n)},_ => {spent == holes : Nat}>

def fixed_cells(height: Nat,+n: Nat,rows: Grid.Grid(height,1n+n),+context: Trace.Context,+at: Nat) -> Bool:
  match height rows:
    case 0n Unit{}: True{}
    case 1n+k Grid.Line{WCon{fill,_},above}:
      Bool.and(Replay.allowed(Trace.row(context,at),fill),fixed_cells(k,n,above,context,1n+at))

# Guarantees: a successful fixed-bit and debit replay records exactly the occupied upper columns and the physical hole total.
# Why it matters: the next row debit is computed from the same cells as the catalog's physical measurement.
law codec_row_sweep_debit_replay_measure:
  for +height: Nat
  for +n: Nat
  for +rows: Grid.Grid(height,1n+n)
  for +context: Trace.Context
  for +at: Nat
  Measured(n,Grid.row_union(1n+n,Grid.row_words(height,1n+n,rows)),Holes.holes(height,1n+n,rows),
    Replay.replay_checks(height,n,rows,context,at))

# Guarantees: all intermediate debit checks are equivalent to the single catalog hole-budget test on the completed rectangle.
# Why it matters: the row replay can use the catalog's exact budget alongside the per-row fixed-bit conditions.
law codec_row_sweep_debit_replay_budget:
  for +height: Nat
  for +n: Nat
  for +rows: Grid.Grid(height,1n+n)
  for +context: Trace.Context
  for +at: Nat
  for fits: {Nat.is_le(height,32n) == True{} : Bool}
  -pending_holes = Bound.charged(Catalog.measure(Grid.native_columns(1n+n,height,Grid.transpose(height,1n+n,rows))))
  {Maybe.is_some(&2,History.Partial<n>,Replay.replay_checks(height,n,rows,context,at)) ==
    Bool.and(fixed_cells(height,n,rows,context,at),Nat.is_le(pending_holes,Replay.hole_cap(context))) : Bool}
