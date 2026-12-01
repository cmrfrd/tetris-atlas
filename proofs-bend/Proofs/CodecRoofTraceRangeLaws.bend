import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game

# 221. Native upper codes of a playable tall board

# Guarantees: shifting the columns of a playable tall board down by twelve yields codes in 16 through 255.
# Why it matters: full-board replay can use the exact option-selection law without assuming a separate numeric range.
law codec_roof_live_upper_codes_fit:
  for +board: Game.Board
  for live: {Game.is_lost(board) == False{} : Bool}
  for tall: Roof.Tall(17n,Cells.columns(board))
  {Upper.tall_bytes(Upper.shifted_layout(12n,Cells.columns(board))) == True{} : Bool}
