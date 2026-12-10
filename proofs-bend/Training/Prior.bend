# Dellacherie placement features, evaluated on canonical hard-drop outcomes.
import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Placement.bend as Placement
import ../Tetris/Policy.bend as Policy

def wall() -> U32:
  1048575

def wells(fuel: Nat, +mask: U32, total: Nat, done: Bool) -> Nat:
  match fuel done:
    case 0n _: total
    case 1n+p True{}: total
    case 1n+p False{}:
      +next = U32.and(mask,U32.shr(mask))
      wells(p,next,Nat.add(total,U32.popcount(mask)),U32.is_zero(next))

def column_cost(+left: U32, +center: U32, right: U32) -> Nat:
  +gap = U32.and(U32.and(left,right),U32.not(center))
  horizontal = U32.popcount(U32.xor(left,center))
  vertical = U32.popcount(U32.xor(center,U32.or(U32.shl(center),1)))
  holes = Nat.sub(Game.height(center),U32.popcount(center))
  Nat.add(Nat.add(horizontal,vertical),Nat.add(Nat.mul(4n,holes),wells(20n,gap,0n,U32.is_zero(gap))))

def after_cost(board: Game.Board) -> Nat:
  Game.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} = board
  a_cost = column_cost(wall(),a,b)
  b_cost = column_cost(a,b,c)
  c_cost = column_cost(b,c,d)
  d_cost = column_cost(c,d,e)
  e_cost = column_cost(d,e,f)
  f_cost = column_cost(e,f,g)
  g_cost = column_cost(f,g,h)
  h_cost = column_cost(g,h,i)
  i_cost = column_cost(h,i,j)
  j_cost = column_cost(i,j,wall())
  right_border = U32.popcount(U32.xor(j,wall()))
  Nat.add(Nat.add(Nat.add(a_cost,b_cost),Nat.add(c_cost,d_cost)),
    Nat.add(Nat.add(Nat.add(e_cost,f_cost),Nat.add(g_cost,h_cost)),Nat.add(Nat.add(i_cost,j_cost),right_border)))

def piece_cells(shape: Game.Shape) -> U32:
  Game.Shape{a,b,c,d,width} = shape
  U32.or(U32.or(Game.packed_cells(a),Game.packed_cells(b)),
    U32.or(Game.packed_cells(c),Game.packed_cells(d)))

def twice_landing_height(window: Game.Window4, +shape: Game.Shape) -> Nat:
  +placed = U32.shrn(piece_cells(shape),Placement.landing_shift(window,shape))
  Nat.add(U32.ctz(placed),Nat.sub(Game.height(placed),1n))

def removed_cells(+rows: U32, old: Game.Window4, placed: Game.Window4) -> Nat:
  Game.Window4{a,b,c,d} = old
  Game.Window4{p,q,r,s} = placed
  Nat.add(Nat.add(U32.popcount(U32.and(rows,U32.xor(a,p))),U32.popcount(U32.and(rows,U32.xor(b,q)))),
    Nat.add(U32.popcount(U32.and(rows,U32.xor(c,r))),U32.popcount(U32.and(rows,U32.xor(d,s)))))

def eroded(lines: Nat, board: Game.Board, column: Nat, old: Game.Window4, +placed: Game.Window4) -> Nat:
  rows = Game.full_rows(Game.put_window(column,board,placed))
  Nat.mul(lines,removed_cells(rows,old,placed))

def erosion(lines: Nat, board: Game.Board, column: Nat, shape: Game.Shape, +window: Game.Window4) -> Nat:
  match lines:
    case 0n: 0n
    case 1n++n:
      eroded(1n+n,board,column,window,Game.place_window(window,shape))

def move_cost(+board: Game.Board, +column: Nat, +shape: Game.Shape, +window: Game.Window4, lines: Nat) -> Nat:
  Nat.add(twice_landing_height(window,shape),Nat.sub(32n,Nat.mul(2n,erosion(lines,board,column,shape,window))))

def placement_cost(+before: Game.Board, +shape: Game.Shape, +column: Nat, lines: Nat, after: Game.Board) -> Nat:
  Nat.add(Nat.mul(2n,after_cost(after)),move_cost(before,column,shape,Game.read_window(column,before),lines))

def cost(turn: Game.Turn, move: Policy.AtlasMove, state: Game.State, lines: Nat) -> Nat:
  Game.Turn{before,remaining,piece} = turn
  Policy.AtlasMove{rotation,column} = move
  Game.State{after,bag} = state
  placement_cost(before,Game.shape(piece,rotation),column,lines,after)
