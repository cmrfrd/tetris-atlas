import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofFit.bend as Fit
import ../Tetris/Game.bend as Game
import ../Tetris/History.bend as History
import ../Tetris/State.bend as State

# 457. Full-height exclusion by sprite fit at a gapped ceiling

# Guarantees: every fit-only exclusion also fails the original fit-and-contact filter.
# Why it matters: relaxing a last-drop prerequisite keeps every legal arrival and can simplify counting whole classes.
law codec_roof_fit_subset:
  for +board: Game.Board
  for rejected: {Fit.excluded(board) == True{} : Bool}
  {Roof.excluded(board) == True{} : Bool}

# Guarantees: no successful history from empty can arrive at a board excluded by the fit-only test.
# Why it matters: a codec can discard these boards even when earlier boards reached any playable height.
law codec_roof_fit_unreachable:
  for +records: +List<History.PlayRecord>
  for +end: Game.State
  for history: History.GameHistory(records,Game.init(),end)
  {Fit.excluded(State.state_board(end)) == False{} : Bool}
