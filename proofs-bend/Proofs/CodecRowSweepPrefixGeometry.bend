import Base
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasksLaws.bend as Masks
import ./CodecRowSweepBoardAlignment.bend as Alignment
import ./CodecRowSweepBoardAlignmentLaws.bend as Align
import ./CodecRowSweepBoardReplayLaws.bend as Board
import ./CodecRowSweepCompleted.bend as CompletedProof
import ./CodecRowSweepCompletedLaws.bend as Completed
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepPrefixGeometryLaws.bend as Laws
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepRowPlaneLaws.bend as Plane
import ./CodecRowSweepTraceLaws.bend as Trace

def Laws.codec_row_sweep_prefix_context(height,done,cap,quota,ones,zeros):
  +width = List.length(&2,Word(height),done)
  +closed = Grid.transpose(width,height,Completed.columns(height,done))
  +full = Completed.completed(True{},height,done)
  +occupied = Completed.completed(False{},height,done)
  +f : U32 = U32{Grid.fit(32n,height,full)}
  +o : U32 = U32{Grid.fit(32n,height,occupied)}
  +native = Columns.masks(height,done,Columns.seed(height),0)
  +typed : Charge.PackedColumns = Charge.PackedColumns{f,o,0}
  +model = Align.context(height,width,closed,cap,quota,ones,zeros)
  Equal.trans(Trace.Context,Laws.from_masks(cap,quota,ones,zeros,native),Laws.from_masks(cap,quota,ones,zeros,typed),model,
    Equal.cong(Charge.PackedColumns,Trace.Context,Laws.from_masks(cap,quota,ones,zeros),native,typed,
      Completed.codec_row_sweep_completed_row_masks(height,done)),
    (%Equal.sym(Word(height),full,Masks.rows_mask(True{},height,width,closed),Completed.codec_row_sweep_completed_physical_rows(True{},height,done)) :
      {Trace.Context{cap,quota,ones,zeros,U32{Grid.fit(32n,height,_)},o} == model : Trace.Context}
     %Equal.sym(Word(height),occupied,Masks.rows_mask(False{},height,width,closed),Completed.codec_row_sweep_completed_physical_rows(False{},height,done)) :
      {Trace.Context{cap,quota,ones,zeros,Align.pack(True{},height,width,closed),U32{Grid.fit(32n,height,_)}} == model : Trace.Context}
     {==}))

def Laws.codec_row_sweep_prefix_geometry(height,n,done,pending,cap,quota,ones,zeros,fits):
  +width = List.length(&2,Word(height),done)
  +closed = Grid.transpose(width,height,Completed.columns(height,done))
  +joined = Plane.join_rows(height,width,1n+n,closed,pending)
  +geometry = Align.catalog_gate(height,Nat.add(width,1n+n),joined)
  +source = Laws.prefix_context(height,done,cap,quota,ones,zeros)
  +target = Align.context(height,width,closed,cap,quota,ones,zeros)
  %Equal.sym(Trace.Context,source,target,Laws.codec_row_sweep_prefix_context(height,done,cap,quota,ones,zeros)) :
    {Replay.replay(n,_,Grid.row_words(height,1n+n,pending),0n) ==
      Board.require_geometry(n,geometry,Replay.replay_checks(height,n,pending,_,0n)) : Maybe<&2,History.Partial<n>>}
  Align.codec_row_sweep_board_catalog_geometry(height,width,n,closed,pending,cap,quota,ones,zeros,fits)
