# The value network observes the live board, the revealed piece and the bag after the draw.
import Base
import ../Tetris/Game.bend as Game

def column_mask() -> U32:
  1048575

def bag_mask() -> U32:
  127

def mask_bits(+n: Nat, -m: Nat, mask: U32, tail: Word(m)) -> Word(Nat.add(n,m)):
  match n:
    case 0n: tail
    case 1n+p:
      +bits = mask
      WCon{U32.is_ne(U32.and(bits,1),0),mask_bits(p,m,U32.shr(bits),tail)}

def bag_bits(mask: U32) -> Word(7n):
  mask_bits(7n,0n,mask,WNil{})

def piece_bits(piece: Game.Piece, tail: Word(7n)) -> Word(14n):
  mask_bits(7n,7n,Game.piece_mask(piece),tail)

def board_bits(board: Game.Board, tail: Word(14n)) -> Word(214n):
  Game.Board{a,b,c,d,e,f,g,h,i,j} = board
  xj = mask_bits(20n,14n,j,tail)
  xi = mask_bits(20n,34n,i,xj)
  xh = mask_bits(20n,54n,h,xi)
  xg = mask_bits(20n,74n,g,xh)
  xf = mask_bits(20n,94n,f,xg)
  xe = mask_bits(20n,114n,e,xf)
  xd = mask_bits(20n,134n,d,xe)
  xc = mask_bits(20n,154n,c,xd)
  xb = mask_bits(20n,174n,b,xc)
  mask_bits(20n,194n,a,xb)

def encode(turn: Game.Turn) -> Word(214n):
  Game.Turn{board,remaining,current} = turn
  board_bits(board,piece_bits(current,bag_bits(remaining)))

# Read past a segment without inspecting its values.
def drop_bits(+n: Nat, -m: Nat, features: Word(Nat.add(n,m))) -> Word(m):
  match n features:
    case 0n tail: tail
    case 1n+p WCon{bit,tail}: drop_bits(p,m,tail)

# Enumerate occupied indices in the same order as the typed input word.
def set_bits(n: Nat, +mask: U32, +offset: U32, tail: +List<U32>) -> +List<U32>:
  match n:
    case 0n: tail
    case 1n+p:
      index = U32.add(offset,U32.from_nat(U32.ctz(mask)))
      Con{index,set_bits(p,U32.and(mask,U32.sub(mask,1)),offset,tail)}

def mask_indices(+mask: U32, offset: U32, tail: +List<U32>) -> +List<U32>:
  set_bits(U32.popcount(mask),mask,offset,tail)

def column_indices(column: U32, offset: U32, tail: +List<U32>) -> +List<U32>:
  mask_indices(U32.and(column,column_mask()),offset,tail)

def board_indices(board: Game.Board, tail: +List<U32>) -> +List<U32>:
  Game.Board{a,b,c,d,e,f,g,h,i,j} = board
  xj = column_indices(j,180,tail)
  xi = column_indices(i,160,xj)
  xh = column_indices(h,140,xi)
  xg = column_indices(g,120,xh)
  xf = column_indices(f,100,xg)
  xe = column_indices(e,80,xf)
  xd = column_indices(d,60,xe)
  xc = column_indices(c,40,xd)
  xb = column_indices(b,20,xc)
  column_indices(a,0,xb)

def indices(turn: Game.Turn) -> +List<U32>:
  Game.Turn{board,remaining,current} = turn
  bag = mask_indices(U32.and(remaining,bag_mask()),207,[])
  board_indices(board,mask_indices(Game.piece_mask(current),200,bag))
