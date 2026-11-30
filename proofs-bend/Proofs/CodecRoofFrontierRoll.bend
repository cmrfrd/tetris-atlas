import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./CodecRoofFrontierLaws.bend as Laws
import ./CodecRoofFrontierWitness.bend as Witness

def roll_agrees(+board: Game.Board, +catalog: +List<Game.Piece>) ->
  {Frontier.with_plan(board, Frontier.assemble(catalog)) == Frontier.transpose(board, catalog) : Bool}:
  match board:
    case Game.Board{a,b,c,d,e,f,g,h,i,j}: {==}

def Laws.codec_roof_frontier_rolling_exact(board):
  Equal.trans(Bool, Frontier.rolling(board), Frontier.transposed(board), Roof.possible(board),
    roll_agrees(board, Game.pieces()), Laws.codec_roof_frontier_transpose_exact(board))

def already(+bits: +List<Bool>) -> {Frontier.ceiling(bits, Frontier.Separated{}) == True{} : Bool}:
  match bits:
    case Nil{}: {==}
    case Con{True{}, tail}: already(tail)
    case Con{False{}, tail}: already(tail)

def after_gap(+bits: +List<Bool>) -> {Frontier.ceiling(bits, Frontier.Gap{}) == Bool.not(Cells.row_all_false(bits)) : Bool}:
  match bits:
    case Nil{}: {==}
    case Con{True{}, tail}: already(tail)
    case Con{False{}, tail}: after_gap(tail)

def first_run(+bits: +List<Bool>) -> {Frontier.ceiling(bits, Frontier.FirstRun{}) == Bool.not(Cells.row_run_suffix(bits)) : Bool}:
  match bits:
    case Nil{}: {==}
    case Con{True{}, tail}: first_run(tail)
    case Con{False{}, tail}: after_gap(tail)

def Laws.codec_roof_frontier_ceiling_exact(bits):
  match bits:
    case Nil{}: {==}
    case Con{True{}, tail}: first_run(tail)
    case Con{False{}, tail}: Laws.codec_roof_frontier_ceiling_exact(tail)
