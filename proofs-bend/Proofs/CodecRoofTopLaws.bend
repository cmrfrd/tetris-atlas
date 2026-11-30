import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/Game.bend as Game

# 97. The upper-eight region for tall boards

type TopSame<-left: U32, -right: U32> is Data:
  SameTop{left_tall: {Nat.is_le(17n, Game.height(left)) == True{} : Bool},
    right_tall: {Nat.is_le(17n, Game.height(right)) == True{} : Bool},
    bits: {U32.shrn(left, 12n) == U32.shrn(right, 12n) : U32}}

def SameAt(+left: Game.Board, +right: Game.Board, +column: Nat) -> Data:
  TopSame<Roof.left_lane(Game.read_window(column, left)), Roof.left_lane(Game.read_window(column, right))>

type TopBoard<-left: Game.Board, -right: Game.Board> is Data:
  SameRoof{
    a: SameAt(left,right,0n), b: SameAt(left,right,1n), c: SameAt(left,right,2n), d: SameAt(left,right,3n), e: SameAt(left,right,4n),
    f: SameAt(left,right,5n), g: SameAt(left,right,6n), h: SameAt(left,right,7n), i: SameAt(left,right,8n), j: SameAt(left,right,9n)
  }

# Guarantees: on a playable board with every column at height 17 or higher, preserving the upper eight rows preserves the executable exclusion decision.
# Why it matters: an upper class can represent every legal lower-row completion with the same height envelope.
law codec_roof_top_eight_board:
  for +left: Game.Board
  for +right: Game.Board
  for live: {Game.is_lost(left) == False{} : Bool}
  for same: TopBoard<left, right>
  {Roof.excluded(left) == Roof.excluded(right) : Bool}
