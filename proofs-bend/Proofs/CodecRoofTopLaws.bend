import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofTopFitSupport.bend as FitSupport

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

def upper_board(board: Game.Board) -> Game.Board:
  Game.Board{a,b,c,d,e,f,g,h,i,j} = board
  Game.Board{FitSupport.keep_upper(a),FitSupport.keep_upper(b),FitSupport.keep_upper(c),FitSupport.keep_upper(d),FitSupport.keep_upper(e),FitSupport.keep_upper(f),FitSupport.keep_upper(g),FitSupport.keep_upper(h),FitSupport.keep_upper(i),FitSupport.keep_upper(j)}

# Guarantees: erasing the lower twelve rows of a playable tall board preserves its canonical roof exclusion.
# Why it matters: the counter can decide roof geometry on the upper layout without introducing a separate assumption about its lower completion.
law codec_roof_projected_board_exact:
  for +board: Game.Board
  for live: {Game.is_lost(board) == False{} : Bool}
  for tall: Roof.Tall(17n,Cells.columns(board))
  {Roof.excluded(board) == Roof.excluded(upper_board(board)) : Bool}

def upper_layout(board: Game.Board) -> +List<U32>:
  Upper.shifted_layout(12n,Cells.columns(board))

# Guarantees: reconstructing the native upper layout gives the exact physical columns of the upper-board projection, in board order.
# Why it matters: selected byte codes determine every lane used in the canonical roof geometry comparison.
law codec_roof_projected_columns_exact:
  for +board: Game.Board
  {Upper.physical_layout(upper_layout(board)) == Cells.columns(upper_board(board)) : +List<U32>}
