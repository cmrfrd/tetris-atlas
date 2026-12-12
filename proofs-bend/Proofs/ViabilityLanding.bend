import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Frame.bend as Frame
import ../Tetris/Placement.bend as P
import ./Arithmetic.bend as A

# 02. Placement and hard drop

# Use the same physical column order as FirstLossSkyline.skyline.
# Fuse the height map and the three-row clamp to keep the proof independent
# of the complete merge and row-clear proofs.
def clamped_heights(bits: +List<U32>) -> +List<Nat>:
  match bits:
    case Nil{}: []
    case Con{x,rest}: Con{Nat.max(3n,G.height(x)),clamped_heights(rest)}

def roof(board: G.Board) -> +List<Nat>:
  clamped_heights(C.columns(board))

def shift(+b: G.Board, +s: G.Shape, +col: Nat) -> Nat:
  P.landing_shift(G.read_window(col,b),s)

# Beyond the wall the zero column also has clamped height three.
def pick(heights: +List<Nat>, k: Nat) -> Nat:
  match heights k:
    case Nil{} _: 3n
    case Con{h,rest} 0n: h
    case Con{h,rest} 1n+n: pick(rest,n)

def project(+k: Nat, +board: G.Board) ->
  {Nat.max(3n,G.height(Frame.col(board,k))) == pick(roof(board),k) : Nat}:
  match k board:
    case 0n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 1n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 2n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 3n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 4n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 5n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 6n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 7n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 8n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 9n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 10n+n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}

# Guarantees: equal roofs give equal clamped column heights at every index, including beyond the right wall.
# Why it matters: later row tests can recover the high columns directly from a common roof.
law roof_column:
  for +a: G.Board
  for +b: G.Board
  for +k: Nat
  for eq: {roof(a) == roof(b) : +List<Nat>}
  {Nat.max(3n,G.height(Frame.col(a,k))) == Nat.max(3n,G.height(Frame.col(b,k))) : Nat}
def roof_column(a,b,k,eq):
  %Equal.sym(Nat,Nat.max(3n,G.height(Frame.col(a,k))),pick(roof(a),k),project(k,a)) :
    {_ == Nat.max(3n,G.height(Frame.col(b,k))) : Nat}
  %Equal.sym(Nat,Nat.max(3n,G.height(Frame.col(b,k))),pick(roof(b),k),project(k,b)) :
    {pick(roof(a),k) == _ : Nat}
  Equal.cong(+List<Nat>,Nat,xs => pick(xs,k),roof(a),roof(b),eq)

def saturated(+x: Nat) -> {25n == Nat.min(25n+x,25n) : Nat}:
  match x:
    case 0n: {==}
    case 1n+n: {==}

# Every active lane starts at 28 + bottom. Subtracting 0, 1, 2 or 3
# leaves at least 25. For all greater heights clamping is the identity.
def low(+bottom: Nat, +h: Nat) ->
  {Nat.min(Nat.sub(28n+bottom,h),25n) == Nat.min(Nat.sub(28n+bottom,Nat.max(3n,h)),25n) : Nat}:
  match h:
    case 0n: saturated(bottom)
    case 1n: saturated(bottom)
    case 2n: saturated(bottom)
    case 3n+n: {==}

def distances(+p: U32, +x: U32, +y: U32, +empty: Bool,
  eq: {Nat.max(3n,G.height(x)) == Nat.max(3n,G.height(y)) : Nat}) ->
  {Nat.min(G.distance_if(p,x,empty),25n) == Nat.min(G.distance_if(p,y,empty),25n) : Nat}:
  match empty:
    case True{}: {==}
    case False{}:
      +d = {28n+G.bottom(p) : Nat}
      %Equal.sym(Nat,Nat.min(Nat.sub(d,G.height(x)),25n),Nat.min(Nat.sub(d,Nat.max(3n,G.height(x))),25n),
        low(G.bottom(p),G.height(x))) : {_ == Nat.min(Nat.sub(d,G.height(y)),25n) : Nat}
      %Equal.sym(Nat,Nat.max(3n,G.height(x)),Nat.max(3n,G.height(y)),eq) :
        {Nat.min(Nat.sub(d,_),25n) == Nat.min(Nat.sub(d,G.height(y)),25n) : Nat}
      Equal.sym(Nat,Nat.min(Nat.sub(d,G.height(y)),25n),Nat.min(Nat.sub(d,Nat.max(3n,G.height(y))),25n),
        low(G.bottom(p),G.height(y)))

# Truncation commutes with each binary minimum in landing_shift.
def distribute(+x: Nat, +y: Nat, +n: Nat) ->
  {Nat.min(Nat.min(x,y),n) == Nat.min(Nat.min(x,n),Nat.min(y,n)) : Nat}:
  match x y n:
    case 0n _ _: {==}
    case 1n+a 0n 0n: {==}
    case 1n+a 0n 1n+b: {==}
    case 1n+a 1n+b 0n: {==}
    case 1n++a 1n++b 1n++k:
      Equal.cong(Nat,Nat,v => 1n+v,Nat.min(Nat.min(a,b),k),Nat.min(Nat.min(a,k),Nat.min(b,k)),
        distribute(a,b,k))

def pair(+a: Nat, +b: Nat, +c: Nat, +d: Nat,
  ac: {Nat.min(a,25n) == Nat.min(c,25n) : Nat},
  bd: {Nat.min(b,25n) == Nat.min(d,25n) : Nat}) ->
  {Nat.min(Nat.min(a,b),25n) == Nat.min(Nat.min(c,d),25n) : Nat}:
  %Equal.sym(Nat,Nat.min(Nat.min(c,d),25n),Nat.min(Nat.min(c,25n),Nat.min(d,25n)),distribute(c,d,25n)) :
    {Nat.min(Nat.min(a,b),25n) == _ : Nat}
  %ac : {Nat.min(Nat.min(a,b),25n) == Nat.min(_,Nat.min(d,25n)) : Nat}
  %bd : {Nat.min(Nat.min(a,b),25n) == Nat.min(Nat.min(a,25n),_) : Nat}
  distribute(a,b,25n)

def columns(+board: G.Board, +k: Nat) -> G.Window4:
  G.Window4{Frame.col(board,k),Frame.col(board,1n+k),Frame.col(board,2n+k),Frame.col(board,3n+k)}

def read(+k: Nat, +board: G.Board) ->
  {G.read_window(k,board) == columns(board,k) : G.Window4}:
  match k board:
    case 0n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 1n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 2n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 3n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 4n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 5n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 6n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 7n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 8n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 9n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}
    case 10n+n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}

def lane(+a: G.Board, +p: U32, +k: Nat) -> Nat:
  G.distance(p,Frame.col(a,k))

def same_lane(+a: G.Board, +b: G.Board, +p: U32, +k: Nat,
  eq: {roof(a) == roof(b) : +List<Nat>}) ->
  {Nat.min(lane(a,p,k),25n) == Nat.min(lane(b,p,k),25n) : Nat}:
  distances(p,Frame.col(a,k),Frame.col(b,k),U32.is_zero(p),roof_column(a,b,k,eq))

def two(+a: G.Board, +p: U32, +q: U32, +k: Nat) -> Nat:
  Nat.min(lane(a,p,k),lane(a,q,1n+k))

def same_two(+a: G.Board, +b: G.Board, +p: U32, +q: U32, +k: Nat,
  +eq: {roof(a) == roof(b) : +List<Nat>}) ->
  {Nat.min(two(a,p,q,k),25n) == Nat.min(two(b,p,q,k),25n) : Nat}:
  pair(lane(a,p,k),lane(a,q,1n+k),lane(b,p,k),lane(b,q,1n+k),
    same_lane(a,b,p,k,eq),same_lane(a,b,q,1n+k,eq))

# Guarantees: equal roofs give equal shifts truncated at 25, for every shape and column.
# Why it matters: a shift of 25 or more puts even the highest sprite bit at or below row seven.
law roof_shift:
  for +a: G.Board
  for +b: G.Board
  for +s: G.Shape
  for +col: Nat
  for +eq: {roof(a) == roof(b) : +List<Nat>}
  {Nat.min(shift(a,s,col),25n) == Nat.min(shift(b,s,col),25n) : Nat}
def roof_shift(a,b,s,col,eq):
  match s:
    case G.Shape{+p,+q,+r,+t,+width}:
      +shape = {G.Shape{p,q,r,t,width} : G.Shape}
      %Equal.sym(G.Window4,G.read_window(col,a),columns(a,col),read(col,a)) :
        {Nat.min(P.landing_shift(_,shape),25n) == Nat.min(shift(b,shape,col),25n) : Nat}
      %Equal.sym(G.Window4,G.read_window(col,b),columns(b,col),read(col,b)) :
        {Nat.min(P.landing_shift(columns(a,col),shape),25n) == Nat.min(P.landing_shift(_,shape),25n) : Nat}
      pair(two(a,p,q,col),two(a,r,t,2n+col),two(b,p,q,col),two(b,r,t,2n+col),
        same_two(a,b,p,q,col,eq),same_two(a,b,r,t,2n+col,eq))

def below(+k: Nat, +x: Nat, +y: Nat, eq: {Nat.min(x,k) == Nat.min(y,k) : Nat},
  small: {Nat.is_le(1n+x,k) == True{} : Bool}) -> {x == y : Nat}:
  match k x y:
    case 0n x y: Empty.absurd({x == y : Nat},A.false_true(small))
    case 1n+k 0n 0n: {==}
    case 1n++k 0n 1n++y:
      Empty.absurd({0n == 1n+y : Nat},A.succ_ne_zero(Nat.min(y,k),
        Equal.sym(Nat,0n,1n+Nat.min(y,k),eq)))
    case 1n++k 1n++x 0n:
      Empty.absurd({1n+x == 0n : Nat},A.succ_ne_zero(Nat.min(x,k),eq))
    case 1n++k 1n++x 1n++y:
      Equal.cong(Nat,Nat,v => 1n+v,x,y,below(k,x,y,
        Equal.cong(Nat,Nat,A.predecessor,1n+Nat.min(x,k),1n+Nat.min(y,k),eq),small))

# Guarantees: equal roofs give the same actual shift whenever the first shift is at most 24.
# Why it matters: the entire landed sprite is then common, including any bits above row seven.
law roof_shift_exact:
  for +a: G.Board
  for +b: G.Board
  for +s: G.Shape
  for +col: Nat
  for eq: {roof(a) == roof(b) : +List<Nat>}
  for small: {Nat.is_le(shift(a,s,col),24n) == True{} : Bool}
  {shift(a,s,col) == shift(b,s,col) : Nat}
def roof_shift_exact(a,b,s,col,eq,small):
  below(25n,shift(a,s,col),shift(b,s,col),roof_shift(a,b,s,col,eq),small)

# Guarantees: equal roofs preserve the lower bound of 25 on the actual shift.
# Why it matters: both sprites lie inside seven rows in this case, even if their exact shifts differ.
law roof_shift_high:
  for +a: G.Board
  for +b: G.Board
  for +s: G.Shape
  for +col: Nat
  for eq: {roof(a) == roof(b) : +List<Nat>}
  for high: {Nat.is_le(25n,shift(a,s,col)) == True{} : Bool}
  {Nat.is_le(25n,shift(b,s,col)) == True{} : Bool}
def roof_shift_high(a,b,s,col,eq,high):
  +x = shift(a,s,col)
  +y = shift(b,s,col)
  A.le_trans(25n,Nat.min(y,25n),y,
    A.le_right(25n,Nat.min(x,25n),Nat.min(y,25n),roof_shift(a,b,s,col,eq),A.min_lower(25n,x,25n,high,{==})),
    A.min_le_l(y,25n))
