# 18. Renewal at the empty-board refill
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Placement.bend as P
import ../Tetris/Frame.bend as F
import ../Tetris/Occupancy.bend as O
import ../Tetris/RowRestore.bend as R
import ./Arithmetic.bend as A
import ./BoardHeight.bend as H
import ./Height.bend as Height
import ./Support.bend as Support
import ./Limits.bend as Limits
import ./Frame.bend as Frame
import ./OccupancyDrop.bend as Drop
import ./Budget.bend as Budget
import ./RowRestore.bend as Restore

# Both skew orientations have a lane with its highest bit at 30,
# next to a lane reaching bit 31. The common shift preserves this step.
def strict(+n: Nat,+s: Nat, bound: {Nat.is_le(s,n) == True{} : Bool},
  bad: {Nat.is_le(Nat.sub(1n+n,s),Nat.sub(n,s)) == True{} : Bool}) -> Empty:
  match n s:
    case 0n 0n: A.false_true(bad)
    case 1n++k 0n: strict(k,0n,A.zero_le(k),A.le_right(1n+k,k,Nat.sub(k,0n),Equal.sym(Nat,Nat.sub(k,0n),k,A.sub_zero(k)),bad))
    case 0n 1n+i: A.false_true(bound)
    case 1n++k 1n++i: strict(k,i,bound,bad)

def lane(+old: U32,+p: U32,+s: Nat) -> U32:
  U32.or(old,U32.shrn(G.packed_cells(p),s))

def unequal(+a: U32,+b: U32,+p: U32,+s: Nat,+base: Nat,
  height: {Nat.is_le(G.height(a),20n) == True{} : Bool},
  reach: {Nat.is_le(s,Nat.sub(base,G.height(a))) == True{} : Bool},
  ceiling: {Nat.is_le(base,31n) == True{} : Bool},
  top: {G.height(G.packed_cells(p)) == 31n : Nat},
  same: {lane(a,p,s) == lane(b,G.col_1100(),s) : U32}) -> Empty:
  +within = A.le_trans(s,Nat.sub(base,G.height(a)),Nat.sub(31n,G.height(a)),reach,
    Drop.sub_mono(base,G.height(a),31n,G.height(a),ceiling,A.le_refl(G.height(a))))
  +lo = U32.shrn(G.packed_cells(p),s)
  +hi = U32.shrn(G.packed_cells(G.col_1100()),s)
  +low = lane(a,p,s)
  +high = lane(b,G.col_1100(),s)
  +h = Nat.sub(31n,s)
  +shifted = Equal.trans(Nat,G.height(lo),Nat.sub(G.height(G.packed_cells(p)),s),h,
    Height.shrn(s,G.packed_cells(p)),Equal.cong(Nat,Nat,t => Nat.sub(t,s),G.height(G.packed_cells(p)),31n,top))
  bound = Support.inverted(G.height(a),31n,s,A.le_trans(G.height(a),20n,31n,height,{==}),within)
  low_height = Equal.trans(Nat,G.height(low),Nat.max(G.height(a),G.height(lo)),h,H.column_or(a,lo),
    Equal.trans(Nat,Nat.max(G.height(a),G.height(lo)),G.height(lo),h,
      A.max_of_le(G.height(a),G.height(lo),A.le_right(G.height(a),h,G.height(lo),Equal.sym(Nat,G.height(lo),h,shifted),bound)),shifted))
  strict(31n,s,A.le_trans(s,Nat.sub(31n,G.height(a)),31n,within,A.sub_le(31n,G.height(a))),
    A.le_left(G.height(hi),Nat.sub(32n,s),h,Height.shrn(s,G.packed_cells(G.col_1100())),
      A.le_right(G.height(hi),G.height(high),h,
        Equal.trans(Nat,G.height(high),G.height(low),h,Equal.cong(U32,Nat,x => G.height(x),high,low,Equal.sym(U32,low,high,same)),low_height),
        Drop.column_height_right(b,hi))))

# Compare the middle lane to its left or right neighbor. The right
# neighbor is needed only for horizontal Z, which has width three.
def outer(right: Bool) -> Nat:
  match right:
    case False{}: 0n
    case True{}: 2n

def limit(right: Bool) -> Nat:
  match right:
    case False{}: 8n
    case True{}: 7n

def PairEqual(+w: G.Window4,+right: Bool) -> Data:
  {F.field(w,outer(right)) == F.field(w,1n) : U32}

def repeated(+w: G.Window4,+x: U32,+right: Bool,
  same: {w == G.Window4{x,x,x,x} : G.Window4}) -> PairEqual(w,right):
  match right:
    case False{}:
      %Equal.sym(G.Window4,w,G.Window4{x,x,x,x},same) : PairEqual(_,False{})
      {==}
    case True{}:
      %Equal.sym(G.Window4,w,G.Window4{x,x,x,x},same) : PairEqual(_,True{})
      {==}

def unclipped(+k: Nat,+right: Bool,+w: G.Window4,+mask: U32,
  fit: {Nat.is_le(k,limit(right)) == True{} : Bool},
  same: {F.clip(k,w) == G.read_window(k,R.board(G.empty(),mask)) : G.Window4}) -> PairEqual(w,right):
  match k right w:
    case 0n +r +v: repeated(v,R.column(0,mask),r,same)
    case 1n +r +v: repeated(v,R.column(0,mask),r,same)
    case 2n +r +v: repeated(v,R.column(0,mask),r,same)
    case 3n +r +v: repeated(v,R.column(0,mask),r,same)
    case 4n +r +v: repeated(v,R.column(0,mask),r,same)
    case 5n +r +v: repeated(v,R.column(0,mask),r,same)
    case 6n +r +v: repeated(v,R.column(0,mask),r,same)
    case 7n False{} G.Window4{+a,+b,+c,d}:
      %Equal.sym(G.Window4,G.Window4{a,b,c,0},G.Window4{R.column(0,mask),R.column(0,mask),R.column(0,mask),0},same) : PairEqual(_,False{})
      {==}
    case 7n True{} G.Window4{+a,+b,+c,d}:
      %Equal.sym(G.Window4,G.Window4{a,b,c,0},G.Window4{R.column(0,mask),R.column(0,mask),R.column(0,mask),0},same) : PairEqual(_,True{})
      {==}
    case 8n False{} G.Window4{+a,+b,c,d}:
      %Equal.sym(G.Window4,G.Window4{a,b,0,0},G.Window4{R.column(0,mask),R.column(0,mask),0,0},same) : PairEqual(_,False{})
      {==}
    case 8n True{} +v: Empty.absurd(PairEqual(v,True{}),A.false_true(fit))
    case 9n+n False{} +v: Empty.absurd(PairEqual(v,False{}),A.false_true(fit))
    case 9n+n True{} +v: Empty.absurd(PairEqual(v,True{}),A.false_true(fit))

def project(+k: Nat,+right: Bool,+w: G.Window4,+b: G.Board,+mask: U32,
  fit: {Nat.is_le(k,limit(right)) == True{} : Bool},
  same: {G.put_window(k,b,w) == R.board(G.empty(),mask) : G.Board}) -> PairEqual(w,right):
  +placed = G.put_window(k,b,w)
  +flat = R.board(G.empty(),mask)
  unclipped(k,right,w,mask,fit,Equal.trans(G.Window4,F.clip(k,w),G.read_window(k,placed),G.read_window(k,flat),
    Equal.sym(G.Window4,G.read_window(k,placed),F.clip(k,w),Frame.read_put(k,b,w)),
    Equal.cong(G.Board,G.Window4,x => G.read_window(k,x),placed,flat,same)))

def skew(z: Bool) -> G.Piece:
  match z:
    case False{}: G.S{}
    case True{}: G.Z{}

def turn(vertical: Bool) -> G.Rotation:
  match vertical:
    case False{}: G.R0{}
    case True{}: G.R90{}

def side(z: Bool,vertical: Bool) -> Bool:
  Bool.and(z,Bool.not(vertical))

# The common shift cannot exceed the clearance of any selected lane.
def bounds(+w: G.Window4,+shape: G.Shape) -> Type:
  G.Window4{a,b,c,d} = w
  G.Shape{p,q,r,u,width} = shape
  +s = P.landing_shift(w,shape)
  {Nat.is_le(s,G.distance(p,a)) == True{} : Bool} &
  {Nat.is_le(s,G.distance(q,b)) == True{} : Bool} &
  {Nat.is_le(s,G.distance(r,c)) == True{} : Bool}

def clearances(+w: G.Window4,+shape: G.Shape) -> bounds(w,shape):
  match w shape:
    case G.Window4{+a,+b,+c,+d} G.Shape{+p,+q,+r,+u,width}:
      +x = G.distance(p,a)
      +y = G.distance(q,b)
      +z = G.distance(r,c)
      +t = G.distance(u,d)
      +l = Nat.min(x,y)
      +h = Nat.min(z,t)
      +s = Nat.min(l,h)
      (A.le_trans(s,l,x,A.min_le_l(l,h),A.min_le_l(x,y)),
       A.le_trans(s,l,y,A.min_le_l(l,h),A.min_le_r(x,y)),
       A.le_trans(s,h,z,A.min_le_r(l,h),A.min_le_l(z,t)))

def uneven(+z: Bool,+vertical: Bool,+w: G.Window4,heights: P.WindowHeights(w),
  distances: bounds(w,G.shape(skew(z),turn(vertical))),
  flat: PairEqual(G.place_window(w,G.shape(skew(z),turn(vertical))),side(z,vertical))) -> Empty:
  match z vertical w:
    case False{} False{} G.Window4{+a,+b,+c,+d}:
      (ha,hb,hc,hd) = heights
      (da,db,dc) = distances
      +s = P.landing_shift(G.Window4{a,b,c,d},G.shape(G.S{},G.R0{}))
      unequal(a,b,G.col_0100(),s,30n,ha,da,{==},{==},flat)
    case False{} True{} G.Window4{+a,+b,+c,+d}:
      (ha,hb,hc,hd) = heights
      (da,db,dc) = distances
      +s = P.landing_shift(G.Window4{a,b,c,d},G.shape(G.S{},G.R90{}))
      unequal(b,a,G.col_0110(),s,29n,hb,db,{==},{==},
        Equal.sym(U32,lane(a,G.col_1100(),s),lane(b,G.col_0110(),s),flat))
    case True{} False{} G.Window4{+a,+b,+c,+d}:
      (ha,hb,hc,hd) = heights
      (da,db,dc) = distances
      +s = P.landing_shift(G.Window4{a,b,c,d},G.shape(G.Z{},G.R0{}))
      unequal(c,b,G.col_0100(),s,30n,hc,dc,{==},{==},flat)
    case True{} True{} G.Window4{+a,+b,+c,+d}:
      (ha,hb,hc,hd) = heights
      (da,db,dc) = distances
      +s = P.landing_shift(G.Window4{a,b,c,d},G.shape(G.Z{},G.R90{}))
      unequal(a,b,G.col_0110(),s,29n,ha,da,{==},{==},flat)

# Restore the cleared rows before comparing the two heights. An empty
# successor would reconstruct ten copies of one column, even with gaps.
def Recovered(+b: G.Board,+s: G.Shape,+k: Nat,out: G.Outcome) -> Type:
  match out:
    case G.Invalid{}: Unit
    case G.TopOut{}: Unit
    case G.Played{G.State{child,m},n}:
      {Nat.is_le(k,Nat.sub(10n,P.shape_width(s))) == True{} : Bool} &
      {R.board(child,G.full_rows(G.merge(b,s,k))) == G.merge(b,s,k) : G.Board}

def finished(+b: G.Board,+s: G.Shape,+k: Nat,m: U32,+child: G.Board,n: Nat,lost: Bool,
  fit: {Nat.is_le(k,Nat.sub(10n,P.shape_width(s))) == True{} : Bool},
  back: {R.board(child,G.full_rows(G.merge(b,s,k))) == G.merge(b,s,k) : G.Board}) ->
  Recovered(b,s,k,G.finish_if(child,m,n,lost)):
  match lost:
    case True{}: Unit{}
    case False{}: (fit,back)

def cleared(+b: G.Board,+s: G.Shape,+k: Nat,m: U32,result: G.Board & Nat,
  fit: {Nat.is_le(k,Nat.sub(10n,P.shape_width(s))) == True{} : Bool},
  back: {R.board(O.result(result),G.full_rows(G.merge(b,s,k))) == G.merge(b,s,k) : G.Board}) ->
  Recovered(b,s,k,G.finish(m,result)):
  match result:
    case (+child,n): finished(b,s,k,m,child,n,G.is_lost(child),fit,back)

def attempt(+b: G.Board,+s: G.Shape,+k: Nat,m: U32,ok: Bool,
  normal: {G.full_rows(b) == 0 : U32},
  tested: {Nat.is_le(k,Nat.sub(10n,P.shape_width(s))) == ok : Bool}) -> Recovered(b,s,k,G.play_if(b,m,s,k,ok)):
  match ok:
    case False{}: Unit{}
    case True{}:
      +placed = G.merge(b,s,k)
      +mask = G.full_rows(placed)
      cleared(b,s,k,m,G.clear(4n,mask,placed,0n,U32.is_zero(mask)),tested,Restore.clear_lift(placed,G.clear(4n,mask,placed,0n,U32.is_zero(mask)),Budget.clear_exact(b,s,k,normal)))

def recover(+b: G.Board,+s: G.Shape,+k: Nat,m: U32,normal: {G.full_rows(b) == 0 : U32}) ->
  Recovered(b,s,k,G.play_shape(b,m,s,k)):
  match s:
    case G.Shape{a,c,d,e,+width}:
      attempt(b,G.Shape{a,c,d,e,width},k,m,Nat.is_le(k,Nat.sub(10n,width)),normal,{==})

def room(+z: Bool,+v: Bool,+k: Nat,
  fit: {Nat.is_le(k,Nat.sub(10n,P.shape_width(G.shape(skew(z),turn(v))))) == True{} : Bool}) ->
  {Nat.is_le(k,limit(side(z,v))) == True{} : Bool}:
  match z v:
    case False{} False{}: A.le_step(k,7n,fit)
    case False{} True{}: fit
    case True{} False{}: fit
    case True{} True{}: fit

def impossible(+z: Bool,+v: Bool,+b: G.Board,+k: Nat,m: U32,n: Nat,
  live: {G.is_lost(b) == False{} : Bool},
  restored: Recovered(b,G.shape(skew(z),turn(v)),k,G.Played{G.State{G.empty(),m},n})) -> Empty:
  (fit,back) = restored
  +s = G.shape(skew(z),turn(v))
  +placed = G.merge(b,s,k)
  +mask = G.full_rows(placed)
  +w = G.read_window(k,b)
  uneven(z,v,w,Limits.window_of_live(k,b,live),clearances(w,s),
    project(k,side(z,v),G.place_window(w,s),b,mask,room(z,v,k,fit),Equal.sym(G.Board,R.board(G.empty(),mask),placed,back)))

def vertical(r: G.Rotation) -> Bool:
  match r:
    case G.R0{}: False{}
    case G.R90{}: True{}
    case G.R180{}: False{}
    case G.R270{}: True{}

def orientation(+z: Bool,+r: G.Rotation) ->
  {G.shape(skew(z),r) == G.shape(skew(z),turn(vertical(r))) : G.Shape}:
  match z r:
    case False{} G.R0{}: {==}
    case False{} G.R90{}: {==}
    case False{} G.R180{}: {==}
    case False{} G.R270{}: {==}
    case True{} G.R0{}: {==}
    case True{} G.R90{}: {==}
    case True{} G.R180{}: {==}
    case True{} G.R270{}: {==}

def transfer(+b: G.Board,+s: G.Shape,+k: Nat,+out: G.Outcome,+m: U32,+n: Nat,
  played: {out == G.Played{G.State{G.empty(),m},n} : G.Outcome},
  restored: Recovered(b,s,k,out)) -> Recovered(b,s,k,G.Played{G.State{G.empty(),m},n}):
  %played : Recovered(b,s,k,_)
  restored

# Guarantees: neither S (False) nor Z (True) can finish a perfect clear
# on a live normalized board, for any rotation, column, bag or line count.
# Why it matters: a bag ending with either skew piece excludes an empty
# renewal at that boundary independently of the policy and its history.
law skew_excludes_empty_return:
  for +z: Bool
  for +b: G.Board
  for +bag: U32
  for +r: G.Rotation
  for +k: Nat
  for +m: U32
  for +n: Nat
  for live: {G.is_lost(b) == False{} : Bool}
  for normal: {G.full_rows(b) == 0 : U32}
  for played: {G.play(G.Turn{b,bag,skew(z)},r,k) == G.Played{G.State{G.empty(),m},n} : G.Outcome}
  Empty
def skew_excludes_empty_return(z,b,bag,r,k,m,n,live,normal,played):
  +s = G.shape(skew(z),r)
  impossible(z,vertical(r),b,k,m,n,live,
    (%orientation(z,r) : Recovered(b,_,k,G.Played{G.State{G.empty(),m},n})
     transfer(b,s,k,G.play_shape(b,bag,s,k),m,n,played,recover(b,s,k,bag,normal))))
