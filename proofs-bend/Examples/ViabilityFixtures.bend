# 02. Placement and hard drop
import Base
import ../Tetris/Game.bend as G
import ../Tetris/History.bend as H
import ../Tetris/Cells.bend as C
import ../Tetris/State.bend as State
import ../Tetris/Equality.bend as E
import ../Tetris/Occupancy.bend as O
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as Moves

# False selects A, True selects B. Rotations throughout are Bend rotations.
def board(second: Bool) -> G.Board:
  match second:
    case False{}: G.Board{127,58,104,78,115,120,31,49,120,32}
    case True{}:  G.Board{127,34,104,126,115,120,31,49,120,32}

def endpoint(second: Bool) -> G.State:
  G.State{board(second),43}

# Bend J R90 is the Rust J R270 orientation and vice versa.
def ninth(second: Bool) -> H.PlayRecord:
  match second:
    case False{}: H.PlayRecord{G.J{},G.R0{},1n,G.State{G.Board{127,26,8,14,115,120,31,49,120,32},47},0n}
    case True{}: H.PlayRecord{G.J{},G.R90{},2n,G.State{G.Board{127,2,8,62,115,120,31,49,120,32},47},0n}

def trace(+second: Bool) -> +List<H.PlayRecord>:
  [H.PlayRecord{G.L{},G.R90{},6n,G.State{G.Board{0,0,0,0,0,0,7,1,0,0},95},0n},
   H.PlayRecord{G.S{},G.R90{},3n,G.State{G.Board{0,0,0,6,3,0,7,1,0,0},91},0n},
   H.PlayRecord{G.Z{},G.R0{},4n,G.State{G.Board{0,0,0,6,19,24,15,1,0,0},83},0n},
   H.PlayRecord{G.J{},G.R180{},6n,G.State{G.Board{0,0,0,6,19,24,31,17,24,0},19},0n},
   H.PlayRecord{G.O{},G.R0{},4n,G.State{G.Board{0,0,0,6,115,120,31,17,24,0},18},0n},
   H.PlayRecord{G.T{},G.R270{},0n,G.State{G.Board{7,2,0,6,115,120,31,17,24,0},2},0n},
   H.PlayRecord{G.I{},G.R90{},0n,G.State{G.Board{127,2,0,6,115,120,31,17,24,0},0},0n},
   H.PlayRecord{G.T{},G.R180{},7n,G.State{G.Board{127,2,0,6,115,120,31,49,120,32},111},0n},
   ninth(second),H.PlayRecord{G.S{},G.R0{},1n,endpoint(second),0n}]

# Guarantees: each recorded step is an actual draw and play from init through the stated mask-43 endpoint.
# Why it matters: the two boards are reachable, including the refill before the second T.
law viability_histories:
  for +second: Bool
  H.GameHistory(trace(second),G.init(),endpoint(second))
def viability_histories(second):
  match second:
    case False{}: ({==},{==},{==},{==},{==},{==},{==},{==},{==},{==},{==})
    case True{}: ({==},{==},{==},{==},{==},{==},{==},{==},{==},{==},{==})

# Test the post-clear board directly, independently of any skyline test.
def within(board: G.Board) -> Bool:
  U32.is_zero(U32.shrn(O.rows(board),7n))

def step(start: G.State, piece: G.Piece, r: G.Rotation, col: Nat) -> G.Outcome:
  State.play_draw(G.draw(start,piece),r,col)

def heights(columns: +List<U32>) -> +List<Nat>:
  match columns:
    case Nil{}: []
    case Con{x,xs}: Con{G.height(x),heights(xs)}

# Guarantees: equal skylines give the same temporary overflow for L R270 at column 5, but only B clears and returns to seven.
# Why it matters: the post-clear cap test distinguishes these two reachable boards.
law viability_pair:
  {heights(C.columns(board(False{}))) == heights(C.columns(board(True{}))) : +List<Nat>} &
  {within(G.merge(board(False{}),G.shape(G.L{},G.R270{}),5n)) == False{} : Bool} &
  {within(G.merge(board(True{}),G.shape(G.L{},G.R270{}),5n)) == False{} : Bool} &
  {step(endpoint(False{}),G.L{},G.R270{},5n) ==
    G.Played{G.State{G.Board{127,58,104,78,115,248,255,49,120,32},11},0n} : G.Outcome} &
  {step(endpoint(True{}),G.L{},G.R270{},5n) ==
    G.Played{G.State{G.Board{63,2,40,62,51,120,127,17,56,0},11},1n} : G.Outcome}
def viability_pair():
  ({==},{==},{==},{==},{==})

# Mask 43 admits O, I, Z and L. To probe the other three geometries,
# restore only that piece for this draw. Such probes are not legal replies.
def probe(second: Bool, +p: G.Piece, r: G.Rotation, col: Nat) -> G.Outcome:
  step(G.State{board(second),U32.or(43,G.piece_mask(p))},p,r,col)

# Exact acceptance set on the distinct moves. A has none. On B, Z and
# L are available, while T and J only occur in the geometry probes.
def expected(second: Bool, p: G.Piece, r: G.Rotation, col: Nat) -> Bool:
  match second p r col:
    case True{} G.Z{} G.R90{} 6n: True{}
    case True{} G.T{} G.R270{} 6n: True{}
    case True{} G.L{} G.R270{} 5n: True{}
    case True{} G.J{} G.R270{} 6n: True{}
    case _ _ _ _: False{}

def admitted(out: G.Outcome, accepted: Bool) -> Bool:
  match out accepted:
    case G.Played{G.State{b,m},lines} True{}: within(b)
    case G.Played{G.State{b,m},lines} False{}: Bool.not(within(b))
    case _ _: False{}

def same(left: G.Outcome, right: G.Outcome) -> Bool:
  match left right:
    case G.Played{x,n} G.Played{y,m}: Bool.and(E.state_same(x,y),Nat.is_eq(n,m))
    case _ _: False{}

def aliases(piece: G.Piece) -> +List<G.Rotation>:
  match piece:
    case G.O{}: [G.R90{},G.R180{},G.R270{}]
    case G.I{}: [G.R180{},G.R270{}]
    case G.S{}: [G.R180{},G.R270{}]
    case G.Z{}: [G.R180{},G.R270{}]
    case _: []

def moves(+alias: Bool, +p: G.Piece) -> +List<P.AtlasMove>:
  match alias:
    case False{}: Moves.actions(p)
    case True{}: Moves.rotation_actions(aliases(p),p)

def check_move(+second: Bool, alias: Bool, +piece: G.Piece, +r: G.Rotation, +col: Nat) -> Bool:
  match alias:
    case False{}: admitted(probe(second,piece,r,col),expected(second,piece,r,col))
    case True{}: same(probe(second,piece,r,col),probe(second,piece,Moves.representative_rotation(piece,r),col))

def check_moves(list: +List<P.AtlasMove>, +alias: Bool, +piece: G.Piece) -> Bool:
  match list:
    case Nil{}: True{}
    case Con{P.AtlasMove{+r,+col},rest}:
      Bool.and(check_move(False{},alias,piece,r,col),
        Bool.and(check_move(True{},alias,piece,r,col),check_moves(rest,alias,piece)))

def sweep(pieces: +List<G.Piece>, +alias: Bool, count: Nat, target: Nat) -> Bool:
  match pieces:
    case Nil{}: Nat.is_eq(count,target)
    case Con{+piece,rest}:
      +list = moves(alias,piece)
      Bool.and(check_moves(list,alias,piece),
        sweep(rest,alias,Nat.add(List.length(&2,P.AtlasMove,list),count),target))

def replay(records: +List<H.PlayRecord>, current: G.State, target: G.State) -> Bool:
  match records:
    case Nil{}: E.state_same(current,target)
    case Con{H.PlayRecord{p,r,col,+next,n},rest}:
      +out = step(current,p,r,col)
      Bool.and(same(out,G.Played{next,n}),Bool.and(admitted(out,True{}),replay(rest,next,target)))

def regression() -> Bool:
  Bool.and(replay(trace(False{}),G.init(),endpoint(False{})),
    Bool.and(replay(trace(True{}),G.init(),endpoint(True{})),
      Bool.and(sweep(G.pieces(),False{},0n,162n),sweep(G.pieces(),True{},0n,78n))))

# Guarantees: for each piece the distinct drops on both boards give exactly the expected replies, and every alias reproduces the complete outcome.
# Why it matters: O fails on both boards, but B alone can rescue L with a clear at R270, column 5.
law viability_replies:
  for +piece: G.Piece
  {check_moves(moves(False{},piece),False{},piece) == True{} : Bool} &
  {check_moves(moves(True{},piece),True{},piece) == True{} : Bool}
def viability_replies(piece):
  match piece:
    case G.O{}: ({==},{==})
    case G.I{}: ({==},{==})
    case G.S{}: ({==},{==})
    case G.Z{}: ({==},{==})
    case G.T{}: ({==},{==})
    case G.L{}: ({==},{==})
    case G.J{}: ({==},{==})

def report(ok: Bool) -> IO(Unit):
  match ok:
    case True{}: IO.print("Both ten-draw traces passed. Checked 162 distinct drops and 78 aliases per board.")
    case False{}: IO.exit(1)

def main() -> IO(Unit):
  report(regression())
