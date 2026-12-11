import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Frame.bend as F
import ../Tetris/Placement.bend as P
import ./Arithmetic.bend as A
import ./FullClear.bend as Clear
import ./FirstLossBagWidth.bend as Bits
import ./FirstLossColumnLoad.bend as Load
import ./Count.bend as Count
import ./Horizontal.bend as Horizontal
import ./Sprite.bend as Sprite

# 2. The column profile of a move is independent of the landing board
#
# When packed sprite bits shift down, a column can only lose cells. Both
# the unshifted and the actual landing windows have four cells. Consequently
# the loss in each individual column is zero, whichever landing was chosen.
def removed(+word: U32, shift: Nat) -> Nat:
  match shift:
    case 0n: 0n
    case 1n++n: Nat.add(removed(word,n),C.weight(Bits.low(U32.shrn(word,n))))

def lost_bits(+word: U32, +shift: Nat) ->
  {Nat.add(removed(word,shift),C.column_count(U32.shrn(word,shift))) == C.column_count(word) : Nat}:
  match shift:
    case 0n: {==}
    case 1n++n:
      +v = U32.shrn(word,n)
      +old = removed(word,n)
      +bit = C.weight(Bits.low(v))
      +after = C.column_count(U32.shr(v))
      Equal.trans(Nat,Nat.add(Nat.add(old,bit),after),Nat.add(old,Nat.add(bit,after)),C.column_count(word),
        A.add_assoc(old,bit,after),Equal.trans(Nat,Nat.add(old,Nat.add(bit,after)),Nat.add(old,C.column_count(v)),C.column_count(word),
          Equal.cong(Nat,Nat,z => Nat.add(old,z),Nat.add(bit,after),C.column_count(v),Bits.split(v)),lost_bits(word,n)))

def removed_window(shape: G.Shape, +shift: Nat) -> +List<Nat>:
  G.Shape{a,b,c,d,w} = shape
  [removed(G.packed_cells(a),shift),removed(G.packed_cells(b),shift),removed(G.packed_cells(c),shift),removed(G.packed_cells(d),shift)]

def cells_window(win: G.Window4) -> +List<Nat>:
  G.Window4{a,b,c,d} = win
  [C.column_count(a),C.column_count(b),C.column_count(c),C.column_count(d)]

def plus(xs: +List<Nat>, ys: +List<Nat>) -> +List<Nat>:
  match xs ys:
    case Con{x,rest} Con{y,tail}: Con{Nat.add(x,y),plus(rest,tail)}
    case _ _: []

def total_of(+w: G.Window4) -> {Count.sum(cells_window(w)) == C.window_total(w) : Nat}:
  match w:
    case G.Window4{a,b,c,d}: {==}

def profile_sum(+shape: G.Shape, +shift: Nat) ->
  {plus(removed_window(shape,shift),cells_window(P.sprite_window(shape,shift))) == cells_window(P.sprite_window(shape,0n)) : +List<Nat>}:
  match shape:
    case G.Shape{+a,+b,+c,+d,w}:
      +v0 = G.packed_cells(a)
      +v1 = G.packed_cells(b)
      +v2 = G.packed_cells(c)
      +v3 = G.packed_cells(d)
      %Equal.sym(Nat,Nat.add(removed(v0,shift),C.column_count(U32.shrn(v0,shift))),C.column_count(v0),lost_bits(v0,shift)) :
        {[_,Nat.add(removed(v1,shift),C.column_count(U32.shrn(v1,shift))),Nat.add(removed(v2,shift),C.column_count(U32.shrn(v2,shift))),Nat.add(removed(v3,shift),C.column_count(U32.shrn(v3,shift)))] == [C.column_count(v0),C.column_count(v1),C.column_count(v2),C.column_count(v3)] : +List<Nat>}
      %Equal.sym(Nat,Nat.add(removed(v1,shift),C.column_count(U32.shrn(v1,shift))),C.column_count(v1),lost_bits(v1,shift)) :
        {[C.column_count(v0),_,Nat.add(removed(v2,shift),C.column_count(U32.shrn(v2,shift))),Nat.add(removed(v3,shift),C.column_count(U32.shrn(v3,shift)))] == [C.column_count(v0),C.column_count(v1),C.column_count(v2),C.column_count(v3)] : +List<Nat>}
      %Equal.sym(Nat,Nat.add(removed(v2,shift),C.column_count(U32.shrn(v2,shift))),C.column_count(v2),lost_bits(v2,shift)) :
        {[C.column_count(v0),C.column_count(v1),_,Nat.add(removed(v3,shift),C.column_count(U32.shrn(v3,shift)))] == [C.column_count(v0),C.column_count(v1),C.column_count(v2),C.column_count(v3)] : +List<Nat>}
      %Equal.sym(Nat,Nat.add(removed(v3,shift),C.column_count(U32.shrn(v3,shift))),C.column_count(v3),lost_bits(v3,shift)) :
        {[C.column_count(v0),C.column_count(v1),C.column_count(v2),_] == [C.column_count(v0),C.column_count(v1),C.column_count(v2),C.column_count(v3)] : +List<Nat>}
      {==}

# If adding nonnegative deficits preserves the total, all deficits vanish.
# The deficit and population vectors are kept the same length by construction.
def split_sum(+xs: +List<Nat>, +ys: +List<Nat>, same: {Count.size(xs) == Count.size(ys) : Nat}) ->
  {Count.sum(plus(xs,ys)) == Nat.add(Count.sum(xs),Count.sum(ys)) : Nat}:
  match xs ys:
    case Nil{} Nil{}: {==}
    case Nil{} Con{y,rest}: Empty.absurd({0n == Count.sum(Con{y,rest}) : Nat},Clear.succ_zero(Count.size(rest),Equal.sym(Nat,0n,1n+Count.size(rest),same)))
    case Con{x,rest} Nil{}: Empty.absurd({0n == Nat.add(Count.sum(Con{x,rest}),0n) : Nat},Clear.succ_zero(Count.size(rest),same))
    case Con{+x,+rest} Con{+y,+tail}:
      Equal.trans(Nat,Count.sum(plus(Con{x,rest},Con{y,tail})),Nat.add(Nat.add(x,y),Nat.add(Count.sum(rest),Count.sum(tail))),
        Nat.add(Count.sum(Con{x,rest}),Count.sum(Con{y,tail})),
        Equal.cong(Nat,Nat,z => Nat.add(Nat.add(x,y),z),Count.sum(plus(rest,tail)),Nat.add(Count.sum(rest),Count.sum(tail)),
          split_sum(rest,tail,Equal.cong(Nat,Nat,A.predecessor,1n+Count.size(rest),1n+Count.size(tail),same))),A.regroup(x,y,Count.sum(rest),Count.sum(tail)))

def no_deficit(+xs: +List<Nat>, +ys: +List<Nat>, same: {Count.size(xs) == Count.size(ys) : Nat}, zero: {Count.sum(xs) == 0n : Nat}) ->
  {plus(xs,ys) == ys : +List<Nat>}:
  match xs ys:
    case Nil{} Nil{}: {==}
    case Nil{} Con{y,rest}: Empty.absurd({[] == Con{y,rest} : +List<Nat>},Clear.succ_zero(Count.size(rest),Equal.sym(Nat,0n,1n+Count.size(rest),same)))
    case Con{x,rest} Nil{}: {==}
    case Con{0n,+rest} Con{+y,+tail}:
      Equal.cong(+List<Nat>,+List<Nat>,z => Con{y,z},plus(rest,tail),tail,no_deficit(rest,tail,Equal.cong(Nat,Nat,A.predecessor,1n+Count.size(rest),1n+Count.size(tail),same),zero))
    case Con{1n++x,+rest} Con{+y,+tail}:
      Empty.absurd({plus(Con{1n+x,rest},Con{y,tail}) == Con{y,tail} : +List<Nat>},Clear.succ_zero(Nat.add(x,Count.sum(rest)),zero))

def equal_vector(+xs: +List<Nat>, +ys: +List<Nat>, +zs: +List<Nat>, +same: {Count.size(xs) == Count.size(ys) : Nat},
  +eq: {plus(xs,ys) == zs : +List<Nat>}, total: {Count.sum(zs) == Count.sum(ys) : Nat}) -> {ys == zs : +List<Nat>}:
  +a = Count.sum(xs)
  +b = Count.sum(ys)
  +proof = Equal.trans(Nat,Nat.add(b,a),Nat.add(a,b),b,A.add_comm(b,a),
    Equal.trans(Nat,Nat.add(a,b),Count.sum(plus(xs,ys)),b,Equal.sym(Nat,Count.sum(plus(xs,ys)),Nat.add(a,b),split_sum(xs,ys,same)),
      Equal.trans(Nat,Count.sum(plus(xs,ys)),Count.sum(zs),b,Equal.cong(+List<Nat>,Nat,Count.sum,plus(xs,ys),zs,eq),total)))
  +zero = A.cancel_left(b,a,0n,Equal.trans(Nat,Nat.add(b,a),b,Nat.add(b,0n),proof,Equal.sym(Nat,Nat.add(b,0n),b,A.add_zero(b))))
  Equal.trans(+List<Nat>,ys,plus(xs,ys),zs,Equal.sym(+List<Nat>,plus(xs,ys),ys,no_deficit(xs,ys,same,zero)),eq)

def equal_length(+s: G.Shape, +n: Nat) ->
  {Count.size(removed_window(s,n)) == Count.size(cells_window(P.sprite_window(s,n))) : Nat}:
  match s:
    case G.Shape{a,b,c,d,w}: {==}

# Guarantees: all four column populations of every canonical landed window
# equal the unshifted tetromino profile, on every raw input window.
law first_loss_window_deposit:
  for +win: G.Window4
  for +piece: G.Piece
  for +r: G.Rotation
  {cells_window(P.sprite_window(G.shape(piece,r),P.landing_shift(win,G.shape(piece,r)))) == cells_window(P.sprite_window(G.shape(piece,r),0n)) : +List<Nat>}
def first_loss_window_deposit(win,piece,r):
  +s = G.shape(piece,r)
  +n = P.landing_shift(win,s)
  +now = P.sprite_window(s,n)
  +raw = P.sprite_window(s,0n)
  equal_vector(removed_window(s,n),cells_window(now),cells_window(raw),equal_length(s,n),profile_sum(s,n),
    Equal.trans(Nat,Count.sum(cells_window(raw)),C.window_total(raw),Count.sum(cells_window(now)),total_of(raw),
      Equal.trans(Nat,C.window_total(raw),4n,Count.sum(cells_window(now)),Sprite.count_window(piece,r,0n,A.zero_le(P.empty_shift(s))),
        Equal.trans(Nat,4n,C.window_total(now),Count.sum(cells_window(now)),Equal.sym(Nat,C.window_total(now),4n,Sprite.actual(win,piece,r)),
          Equal.sym(Nat,Count.sum(cells_window(now)),C.window_total(now),total_of(now))))))


def profile(b: G.Board) -> +List<Nat>:
  G.Board{a,b,c,d,e,f,g,h,i,j} = b
  [C.column_count(a),C.column_count(b),C.column_count(c),C.column_count(d),C.column_count(e),
   C.column_count(f),C.column_count(g),C.column_count(h),C.column_count(i),C.column_count(j)]

# Express horizontal placement on population lists. Positions past the right
# wall are clipped just as in G.put_window. Missing fields have zero load.
def project(width: Nat, start: Nat, cells: +List<Nat>) -> +List<Nat>:
  match width start cells:
    case 0n _ _: []
    case 1n+w 1n+n +xs: Con{0n,project(w,n,xs)}
    case 1n+w 0n Nil{}: Con{0n,project(w,0n,[])}
    case 1n+w 0n Con{x,xs}: Con{x,project(w,0n,xs)}

def position(+col: Nat, +win: G.Window4) ->
  {profile(G.put_window(col,G.empty(),win)) == project(10n,col,cells_window(win)) : +List<Nat>}:
  match col win:
    case 0n G.Window4{a,b,c,d}: {==}
    case 1n G.Window4{a,b,c,d}: {==}
    case 2n G.Window4{a,b,c,d}: {==}
    case 3n G.Window4{a,b,c,d}: {==}
    case 4n G.Window4{a,b,c,d}: {==}
    case 5n G.Window4{a,b,c,d}: {==}
    case 6n G.Window4{a,b,c,d}: {==}
    case 7n G.Window4{a,b,c,d}: {==}
    case 8n G.Window4{a,b,c,d}: {==}
    case 9n G.Window4{a,b,c,d}: {==}
    case 10n+n G.Window4{a,b,c,d}: {==}

def cell_at(index: Nat, xs: +List<Nat>) -> Nat:
  match index xs:
    case _ Nil{}: 0n
    case 0n Con{x,t}: x
    case 1n+i Con{x,t}: cell_at(i,t)

def empty_at(i: Nat) -> {0n == cell_at(i,[]) : Nat}:
  match i:
    case 0n: {==}
    case 1n+n: {==}

def read_load(+b: G.Board,+k: Nat) -> {Load.load(b,k) == cell_at(k,profile(b)) : Nat}:
  match b k:
    case G.Board{a,b,c,d,e,f,g,h,i,j} 0n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 1n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 2n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 3n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 4n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 5n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 6n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 7n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 8n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 9n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 10n++n: empty_at(n)

# Zero-shift packed bits encode the tetromino. The right-wall behavior is
# part of the definition so the projection also has a value for invalid moves.
def deposits(+piece: G.Piece, +r: G.Rotation, +col: Nat) -> +List<Nat>:
  project(10n,col,cells_window(P.sprite_window(G.shape(piece,r),0n)))

# Guarantees: the physical column increment on every played move is computed
# solely from the piece, rotation and horizontal placement.
law first_loss_fixed_deposit:
  for +b: G.Board
  for +m: U32
  for +piece: G.Piece
  for +r: G.Rotation
  for +col: Nat
  for +k: Nat
  for inside: {Nat.is_lt(k,10n) == True{} : Bool}
  for live: {G.is_lost(b) == False{} : Bool}
  Load.ledger(k,Nat.add(Load.load(b,k),cell_at(k,deposits(piece,r,col))),G.play(G.Turn{b,m,piece},r,col))
def first_loss_fixed_deposit(b,m,piece,r,col,k,inside,live):
  +s = G.shape(piece,r)
  +w = G.read_window(col,b)
  +sprite = P.sprite(b,s,col)
  +win = P.sprite_window(s,P.landing_shift(w,s))
  +target = deposits(piece,r,col)
  +left = Load.load(sprite,k)
  +right = cell_at(k,target)
  +eq = Equal.trans(Nat,left,cell_at(k,profile(sprite)),right,read_load(sprite,k),
    Equal.cong(+List<Nat>,Nat,xs => cell_at(k,xs),profile(sprite),target,
      Equal.trans(+List<Nat>,profile(sprite),project(10n,col,cells_window(win)),target,position(col,win),
        Equal.cong(+List<Nat>,+List<Nat>,xs => project(10n,col,xs),cells_window(win),cells_window(P.sprite_window(s,0n)),first_loss_window_deposit(w,piece,r)))))
  %eq : Load.ledger(k,Nat.add(Load.load(b,k),_),G.play(G.Turn{b,m,piece},r,col))
  Load.first_loss_column_load(b,m,piece,r,col,k,inside,live)

def board_total(+b: G.Board) -> {Count.sum(profile(b)) == C.total(b) : Nat}:
  match b:
    case G.Board{a,b,c,d,e,f,g,h,i,j}: {==}

# Guarantees: on a fitting move the ten projected column deposits sum to
# exactly four. Therefore every legal seven-piece block deposits 28 cells.
law first_loss_deposit_four:
  for +piece: G.Piece
  for +r: G.Rotation
  for +col: Nat
  for +fits: {Nat.is_le(col,Nat.sub(10n,P.shape_width(G.shape(piece,r)))) == True{} : Bool}
  {Count.sum(deposits(piece,r,col)) == 4n : Nat}
def first_loss_deposit_four(piece,r,col,fits):
  +s = G.shape(piece,r)
  +win = P.sprite_window(s,0n)
  +b = P.sprite_board(s,col,0n)
  Equal.trans(Nat,Count.sum(deposits(piece,r,col)),Count.sum(profile(b)),4n,
    Equal.cong(+List<Nat>,Nat,Count.sum,deposits(piece,r,col),profile(b),Equal.sym(+List<Nat>,profile(b),deposits(piece,r,col),position(col,win))),
    Equal.trans(Nat,Count.sum(profile(b)),C.total(b),4n,board_total(b),
      Equal.trans(Nat,C.total(b),C.window_total(win),4n,Horizontal.sparse_count(col,win,Horizontal.canonical_fit(piece,r,col,0n,fits)),
        Sprite.count_window(piece,r,0n,A.zero_le(P.empty_shift(s))))))
