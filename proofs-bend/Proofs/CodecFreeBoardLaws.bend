import Base
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecFreeReplayLaws.bend as Replay
import ./CodecResidualResidueLaws.bend as Residue
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRowSweepBoardReplayLaws.bend as Board
import ./CodecRowSweepReplayLaws.bend as Fixed
import ./CodecRowSweepRowPlaneLaws.bend as Plane
import ./CodecRowSweepTraceLaws.bend as Trace

# 386. Whole-board geometry of the unrestricted replay

def occupied(+height: Nat,+done: Nat,+n: Nat,closed: Grid.Grid(height,done),pending: Grid.Grid(height,1n+n)) -> Bool:
  Bool.or(Plane.occupied(height,done,closed),Plane.occupied(height,1n+n,pending))

def phase(status: Replay.Status,occupied: Bool) -> Bool:
  match status:
    case Replay.Rejected{}: True{}
    case Replay.Leading{}: Bool.not(occupied)
    case Replay.Started{_}: occupied

# Guarantees: after the entire physical replay, a live leading status means the processed board is empty and a live started status means it is occupied.
# Why it matters: the leading-empty flag may replace actual occupancy only under this physical invariant.
law codec_free_board_phase:
  for +height: Nat
  for +done: Nat
  for +n: Nat
  for +closed: Grid.Grid(height,done)
  for +pending: Grid.Grid(height,1n+n)
  for +radix: Residue.Radix
  for +context: Trace.Context
  for +at: Nat
  for aligned: Board.Aligned(height,done,closed,context,at)
  -status = Replay.replay(n,radix,context,Grid.row_words(height,1n+n,pending),at)
  {phase(status,occupied(height,done,n,closed,pending)) == True{} : Bool}

# Guarantees: the complete unrestricted replay succeeds exactly when the whole-board row geometry and fixed cells both pass.
# Why it matters: this relates unchecked scan geometry to the existing catalog predicate on the actual board.
law codec_free_board_admission:
  for +height: Nat
  for +done: Nat
  for +n: Nat
  for +closed: Grid.Grid(height,done)
  for +pending: Grid.Grid(height,1n+n)
  for +radix: Residue.Radix
  for +context: Trace.Context
  for +at: Nat
  for aligned: Board.Aligned(height,done,closed,context,at)
  -status = Replay.replay(n,radix,context,Grid.row_words(height,1n+n,pending),at)
  {Replay.mass(status) == Free.flag(Bool.and(Board.board_geometry(height,done,n,closed,pending),Fixed.fixed_cells(height,n,pending,context,at))) : Nat}
