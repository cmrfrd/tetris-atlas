import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofTopLaws.bend as Top
import ./CodecRoofTraceRoofLaws.bend as Trace

# 222. Full-board geometry of the native roof trace

# Guarantees: replay of a playable tall board's upper layout under compatible prefix masks agrees with the full board's canonical roof exclusion.
# Why it matters: the prefix counter applies the same roof decision as the reachability proof to every such board.
law codec_roof_full_board_trace_exact:
  for +prefix: +List<Bool>
  for +board: Game.Board
  for +live: {Game.is_lost(board) == False{} : Bool}
  for +tall: Roof.Tall(17n,Cells.columns(board))
  for fits: {Upper.fits_masks(12n,Upper.masks(10n,prefix),Top.upper_layout(board)) == True{} : Bool}
  {Trace.roof_trace(prefix,Top.upper_layout(board),Frontier.compile()) == Roof.excluded(board) : Bool}
