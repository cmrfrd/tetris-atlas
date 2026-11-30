import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/Game.bend as Game
import ./CodecRoofWindowLaws.bend as Window

# 94. Board filter invariance under a five-cell summary

def SameAt(+a: Game.Board, +b: Game.Board, +column: Nat) -> Data:
  Window.ColumnSame<Roof.left_lane(Game.read_window(column, a)), Roof.left_lane(Game.read_window(column, b))>

type BoardSame<-left: Game.Board, -right: Game.Board> is Data:
  SameBoard{
    a: SameAt(left,right,0n), b: SameAt(left,right,1n), c: SameAt(left,right,2n), d: SameAt(left,right,3n), e: SameAt(left,right,4n),
    f: SameAt(left,right,5n), g: SameAt(left,right,6n), h: SameAt(left,right,7n), i: SameAt(left,right,8n), j: SameAt(left,right,9n)
  }

# Guarantees: for a playable-height board, every board with the same five-cell summary receives the same executable exclusion decision.
# Why it matters: counting can group completions by this finite alphabet while preserving the proved reachability rule.
law codec_roof_five_cell_board:
  for +left: Game.Board
  for +right: Game.Board
  for +live: {Game.is_lost(left) == False{} : Bool}
  for +same: BoardSame<left, right>
  {Roof.excluded(left) == Roof.excluded(right) : Bool}
