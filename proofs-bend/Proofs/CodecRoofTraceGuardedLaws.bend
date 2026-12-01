import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofTopLaws.bend as Top
import ./CodecRoofTraceAdmissionLaws.bend as Available
import ./CodecRoofTraceRoofLaws.bend as Trace

# 240. Full-board roof geometry with upper admission

def guard(+prefix: +List<Bool>,+board: Game.Board) -> Bool:
  Available.admitted(Upper.masks(10n,prefix),Top.upper_layout(board))

# Guarantees: on any playable board the compiled trace agrees with the canonical exclusion gated by upper-column height and prefix compatibility.
# Why it matters: the counted geometry is exact on compatible tall boards and is zero outside that domain.
law codec_roof_full_board_trace_guarded:
  for +prefix: +List<Bool>
  for +board: Game.Board
  for +live: {Game.is_lost(board) == False{} : Bool}
  {Trace.roof_trace(prefix,Top.upper_layout(board),Frontier.compile()) ==
    Bool.and(guard(prefix,board),Roof.excluded(board)) : Bool}
