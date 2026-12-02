import Base
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecFreeHistoryLaws.bend as History
import ./CodecFreeReplayLaws.bend as Replay
import ./CodecResidualResidueLaws.bend as Residue
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRowSweepBoardReplayLaws.bend as Board
import ./CodecRowSweepReplayLaws.bend as Fixed
import ./CodecRowSweepResidueLaws.bend as Cells
import ./CodecRowSweepTraceLaws.bend as Trace

# 387. Physical cell remainder of the unrestricted replay

def Records(status: Replay.Status,+quota: Nat,+cells: Nat) -> Data:
  match status:
    case Replay.Rejected{}: Unit
    case Replay.Leading{}: {cells == 0n : Nat}
    case Replay.Started{residue}: {residue == Nat.mod(cells,1n+quota) : Nat}

# Guarantees: the unrestricted replay records the remainder of the actual pending cells, with zero population in its leading phase.
# Why it matters: the catalog compares occupied cells, independent of how the row sweep groups them.
law codec_free_replay_cells:
  for +n: Nat
  for +radix: Residue.Radix
  for +context: Trace.Context
  for +layout: History.Layout(n)
  for +at: Nat
  Records(Replay.replay(n,radix,context,layout,at),Residue.quota(radix),Cells.cells(1n+n,layout))

# Guarantees: a complete untracked replay contributes one copy exactly when the physical geometry, fixed cells and target remainder pass.
# Why it matters: this covers all parts of the catalog predicate used on the untracked branch once the hole cap is known redundant.
law codec_free_board_filter:
  for +height: Nat
  for +done: Nat
  for +n: Nat
  for +closed: Grid.Grid(height,done)
  for +pending: Grid.Grid(height,1n+n)
  for +radix: Residue.Radix
  for +context: Trace.Context
  for +at: Nat
  for +need: Nat
  for aligned: Board.Aligned(height,done,closed,context,at)
  -layout = Grid.row_words(height,1n+n,pending)
  -status = Replay.replay(n,radix,context,layout,at)
  -accepted = Bool.and(Board.board_geometry(height,done,n,closed,pending),Fixed.fixed_cells(height,n,pending,context,at))
  {Bool.pick(Nat,Nat.is_eq(need,Replay.residue(status)),Replay.mass(status),0n) ==
    Free.flag(Bool.and(accepted,Nat.is_eq(need,Nat.mod(Cells.cells(1n+n,layout),1n+Residue.quota(radix))))) : Nat}
