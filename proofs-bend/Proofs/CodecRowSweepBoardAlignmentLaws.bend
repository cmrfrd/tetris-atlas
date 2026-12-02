import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ./CodecRoofBandRowsLaws.bend as Band
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasksLaws.bend as Masks
import ./CodecRowSweepBoardReplayLaws.bend as Board
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepRowPlaneLaws.bend as Plane
import ./CodecRowSweepTraceLaws.bend as Trace

# 355. Native masks align every row of a physical replay

def pack(+all: Bool,+height: Nat,+width: Nat,closed: Grid.Grid(height,width)) -> U32:
  U32{Grid.fit(32n,height,Masks.rows_mask(all,height,width,closed))}

def context(+height: Nat,+done: Nat,+closed: Grid.Grid(height,done),cap: Nat,quota: Nat,ones: U32,zeros: U32) -> Trace.Context:
  Trace.Context{cap,quota,ones,zeros,pack(True{},height,done,closed),pack(False{},height,done,closed)}

# Guarantees: native replay receives the exact completed-column geometry at every row when its context carries the physical full and occupied masks.
# Why it matters: whole-board replay equality can discharge its per-row alignment using two initialized native words.
law codec_row_sweep_board_alignment:
  for +height: Nat
  for +done: Nat
  for +closed: Grid.Grid(height,done)
  for +cap: Nat
  for +quota: Nat
  for +ones: U32
  for +zeros: U32
  for fits: {Nat.is_le(height,32n) == True{} : Bool}
  Board.Aligned(height,done,closed,context(height,done,closed,cap,quota,ones,zeros),0n)

def catalog_gate(+height: Nat,+width: Nat,board: Grid.Grid(height,width)) -> Bool:
  Band.catalog(Catalog.measure(Grid.native_columns(width,height,Grid.transpose(height,width,board))))

# Guarantees: at row zero with the physical mask context, the structural catalog's complete row rule and the separate fixed-bit and debit replay give the exact native replay result.
# Why it matters: all rows are covered without a per-row hypothesis about the native decoder.
law codec_row_sweep_board_catalog_geometry:
  for +height: Nat
  for +done: Nat
  for +n: Nat
  for +closed: Grid.Grid(height,done)
  for +pending: Grid.Grid(height,1n+n)
  for +cap: Nat
  for +quota: Nat
  for +ones: U32
  for +zeros: U32
  for +fits: {Nat.is_le(height,32n) == True{} : Bool}
  -ctx = context(height,done,closed,cap,quota,ones,zeros)
  -joined = Plane.join_rows(height,done,1n+n,closed,pending)
  -geometry = catalog_gate(height,Nat.add(done,1n+n),joined)
  {Replay.replay(n,ctx,Grid.row_words(height,1n+n,pending),0n) ==
    Board.require_geometry(n,geometry,Replay.replay_checks(height,n,pending,ctx,0n)) : Maybe<&2,History.Partial<n>>}
