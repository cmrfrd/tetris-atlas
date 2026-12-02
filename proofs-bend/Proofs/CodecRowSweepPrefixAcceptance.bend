import Base
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRowSweepBoardAlignmentLaws.bend as Align
import ./CodecRowSweepBoardReplayLaws.bend as Board
import ./CodecRowSweepCompletedLaws.bend as Completed
import ./CodecRowSweepDebitReplay.bend as DebitProof
import ./CodecRowSweepDebitReplayLaws.bend as Debit
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepPrefixAcceptanceLaws.bend as Laws
import ./CodecRowSweepPrefixGeometry.bend as PrefixProof
import ./CodecRowSweepPrefixGeometryLaws.bend as Prefix
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepRowPlaneLaws.bend as Plane

def gated(+n: Nat,geometry: Bool,checks: Maybe<&2,History.Partial<n>>) ->
  {Maybe.is_some(&2,History.Partial<n>,Board.require_geometry(n,geometry,checks)) ==
    Bool.and(geometry,Maybe.is_some(&2,History.Partial<n>,checks)) : Bool}:
  match geometry:
    case False{}: {==}
    case True{}: {==}

def from_masks_cap(+cap: Nat,+quota: Nat,+ones: U32,+zeros: U32,packed: Charge.PackedColumns) ->
  {Replay.hole_cap(Prefix.from_masks(cap,quota,ones,zeros,packed)) == cap : Nat}:
  match packed:
    case Charge.PackedColumns{_,_,_}: {==}

def Laws.codec_row_sweep_prefix_admission(height,n,done,pending,cap,quota,ones,zeros,fits):
  +width = List.length(&2,Word(height),done)
  +closed = Grid.transpose(width,height,Completed.columns(height,done))
  +joined = Plane.join_rows(height,width,1n+n,closed,pending)
  +geometry = Align.catalog_gate(height,Nat.add(width,1n+n),joined)
  +ctx = Prefix.prefix_context(height,done,cap,quota,ones,zeros)
  +actual = Replay.replay(n,ctx,Grid.row_words(height,1n+n,pending),0n)
  +checked = Replay.replay_checks(height,n,pending,ctx,0n)
  +after = Board.require_geometry(n,geometry,checked)
  +present = Maybe.is_some(&2,History.Partial<n>,checked)
  +fixed = Replay.fixed_cells(height,n,pending,ctx,0n)
  +holes = Laws.pending_holes(height,1n+n,pending)
  +old = Bool.and(fixed,Nat.is_le(holes,Replay.hole_cap(ctx)))
  +target = Bool.and(geometry,Bool.and(fixed,Nat.is_le(holes,cap)))
  Equal.trans(Bool,Maybe.is_some(&2,History.Partial<n>,actual),Bool.and(geometry,present),target,
    Equal.trans(Bool,Maybe.is_some(&2,History.Partial<n>,actual),Maybe.is_some(&2,History.Partial<n>,after),Bool.and(geometry,present),
      Equal.cong(Maybe<&2,History.Partial<n>>,Bool,Maybe.is_some(&2,History.Partial<n>),actual,after,
        Prefix.codec_row_sweep_prefix_geometry(height,n,done,pending,cap,quota,ones,zeros,fits)),
      gated(n,geometry,checked)),
    Equal.trans(Bool,Bool.and(geometry,present),Bool.and(geometry,old),target,
      Equal.cong(Bool,Bool,Bool.and(geometry),present,old,Debit.codec_row_sweep_debit_replay_budget(height,n,pending,ctx,0n,fits)),
      Equal.cong(Nat,Bool,k => Bool.and(geometry,Bool.and(fixed,Nat.is_le(holes,k))),Replay.hole_cap(ctx),cap,
        from_masks_cap(cap,quota,ones,zeros,Columns.masks(height,done,Columns.seed(height),0)))))
