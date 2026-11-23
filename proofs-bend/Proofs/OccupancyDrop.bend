import Base
import ../Tetris/Game.bend as G
import ../Rules/Cells.bend as C
import ../Rules/Solid.bend as S
import ../Rules/Occupancy.bend as O
import ../Rules/Placement.bend as P
import ./Occupancy.bend as Occupancy
import ./Arithmetic.bend as A
import ./Height.bend as Height
import ./Limits.bend as Limits
import ./Shift.bend as Shift
import ./Bits.bend as Bits
import ./Merge.bend as Merge
import ./Horizontal.bend as Horizontal
import ../Rules/State.bend as R
import ../Rules/History.bend as H
import ./Bag.bend as Bag
import ./GameHistory.bend as GameHistory

# A clipped contiguous row interval, expressed independently of native shifts.
def span(+n: Nat, start: Nat, size: Nat) -> Word(n):
  match n start:
    case 0n _: WNil{}
    case 1n+p 0n: C.low_mask(1n+p,size)
    case 1n+p 1n+r: WCon{False{},span(p,r,size)}

def zeros(n: Nat) -> {S.zero_bits(n,Word.zero(n)) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p: zeros(p)

def prefix_mask(+n: Nat, +size: Nat) -> {S.prefix_bits(n,C.low_mask(n,size)) == True{} : Bool}:
  match n size:
    case 0n _: {==}
    case 1n+p 0n: zeros(p)
    case 1n+p 1n+r: prefix_mask(p,r)

def zero_or(+n: Nat, +a: Word(n), +b: Word(n), az: {S.zero_bits(n,a) == True{} : Bool}, bz: {S.zero_bits(n,b) == True{} : Bool}) ->
  {S.zero_bits(n,Word.or(n,a,b)) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match a b:
        case WCon{False{},at} WCon{False{},bt}: zero_or(p,at,bt,az,bz)
        case WCon{True{},at} WCon{bh,bt}:
          Empty.absurd({S.zero_bits(1n+p,Word.or(1n+p,WCon{True{},at},WCon{bh,bt})) == True{} : Bool},A.false_true(az))
        case WCon{False{},at} WCon{True{},bt}:
          Empty.absurd({S.zero_bits(1n+p,Word.or(1n+p,WCon{False{},at},WCon{True{},bt})) == True{} : Bool},A.false_true(bz))

def prefix_or(+n: Nat, +a: Word(n), +b: Word(n), ap: {S.prefix_bits(n,a) == True{} : Bool}, bp: {S.prefix_bits(n,b) == True{} : Bool}) ->
  {S.prefix_bits(n,Word.or(n,a,b)) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match a b:
        case WCon{False{},at} WCon{False{},bt}: zero_or(p,at,bt,ap,bp)
        case WCon{False{},at} WCon{True{},bt}: prefix_or(p,at,bt,Occupancy.zero_prefix(p,at,ap),bp)
        case WCon{True{},at} WCon{False{},bt}: prefix_or(p,at,bt,ap,Occupancy.zero_prefix(p,bt,bp))
        case WCon{True{},at} WCon{True{},bt}: prefix_or(p,at,bt,ap,bp)

def zero_height(+n: Nat, +word: Word(n), zero: {S.zero_bits(n,word) == True{} : Bool}) -> {C.height(n,word) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{False{},tail}:
          Equal.cong(Nat,Nat,value => C.height_cons(False{},value),C.height(p,tail),0n,zero_height(p,tail,zero))
        case WCon{True{},tail}:
          Empty.absurd({C.height(1n+p,WCon{True{},tail}) == 0n : Nat},A.false_true(zero))

def tail_start(+height: Nat, +start: Nat, bound: {Nat.is_le(1n+start,C.height_cons(True{},height)) == True{} : Bool}) ->
  {Nat.is_le(start,height) == True{} : Bool}:
  match height:
    case 0n: bound
    case 1n+p: bound

def false_start(+height: Nat, +start: Nat, zero: {height == 0n : Nat}, bound: {Nat.is_le(1n+start,C.height_cons(False{},height)) == True{} : Bool}) -> Empty:
  A.false_true(Equal.trans(Bool,False{},Nat.is_le(1n+start,C.height_cons(False{},height)),True{},
    Equal.cong(Nat,Bool,value => Nat.is_le(1n+start,C.height_cons(False{},value)),0n,height,Equal.sym(Nat,height,0n,zero)),bound))

def prefix_span(+n: Nat, +word: Word(n), +start: Nat, +size: Nat,
  prefix: {S.prefix_bits(n,word) == True{} : Bool}, overlap: {Nat.is_le(start,C.height(n,word)) == True{} : Bool}) ->
  {S.prefix_bits(n,Word.or(n,word,span(n,start,size))) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word start:
        case WCon{head,tail} 0n:
          prefix_or(1n+p,WCon{head,tail},C.low_mask(1n+p,size),prefix,prefix_mask(1n+p,size))
        case WCon{False{},tail} 1n+r:
          Empty.absurd({S.prefix_bits(1n+p,Word.or(1n+p,WCon{False{},tail},span(1n+p,1n+r,size))) == True{} : Bool},
            false_start(C.height(p,tail),r,zero_height(p,tail,prefix),overlap))
        case WCon{True{},tail} 1n+r:
          prefix_span(p,tail,r,size,prefix,tail_start(C.height(p,tail),r,overlap))

# A subtraction bound is equivalent to the corresponding addition bound.
def sub_to_add(+a: Nat, +b: Nat, +c: Nat, bound: {Nat.is_le(Nat.sub(a,b),c) == True{} : Bool}) ->
  {Nat.is_le(a,Nat.add(b,c)) == True{} : Bool}:
  match a b:
    case 0n value: A.zero_le(Nat.add(value,c))
    case 1n+p 0n: bound
    case 1n+p 1n+q: sub_to_add(p,q,c,bound)

def add_to_sub(+a: Nat, +b: Nat, +c: Nat, bound: {Nat.is_le(a,Nat.add(b,c)) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(a,b),c) == True{} : Bool}:
  match a b:
    case 0n value: A.zero_le(c)
    case 1n+p 0n: bound
    case 1n+p 1n+q: add_to_sub(p,q,c,bound)

def sub_flip(+a: Nat, +b: Nat, +c: Nat, bound: {Nat.is_le(Nat.sub(a,b),c) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(a,c),b) == True{} : Bool}:
  add_to_sub(a,c,b,Equal.trans(Bool,Nat.is_le(a,Nat.add(c,b)),Nat.is_le(a,Nat.add(b,c)),True{},
    Equal.cong(Nat,Bool,value => Nat.is_le(a,value),Nat.add(c,b),Nat.add(b,c),A.add_comm(c,b)),sub_to_add(a,b,c,bound)))

def sub_mono(+a: Nat, +b: Nat, +c: Nat, +d: Nat,
  ac: {Nat.is_le(a,c) == True{} : Bool}, db: {Nat.is_le(d,b) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(a,b),Nat.sub(c,d)) == True{} : Bool}:
  match a b c d:
    case 0n bv cv dv: A.zero_le(Nat.sub(cv,dv))
    case 1n+p bv 0n dv: Empty.absurd({Nat.is_le(Nat.sub(1n+p,bv),Nat.sub(0n,dv)) == True{} : Bool},A.false_true(ac))
    case 1n+p 0n 1n+q 0n: ac
    case 1n+p 0n 1n+q 1n+r: Empty.absurd({Nat.is_le(1n+p,Nat.sub(1n+q,1n+r)) == True{} : Bool},A.false_true(db))
    case 1n+p 1n+r 1n+q 0n: A.le_trans(Nat.sub(1n+p,1n+r),1n+p,1n+q,A.sub_le(1n+p,1n+r),ac)
    case 1n+p 1n+r 1n+q 1n+s: sub_mono(p,r,q,s,ac,db)

def height_cons_or(+a: Bool, +b: Bool, +ah: Nat, +bh: Nat,
  bound: {Nat.is_le(ah,bh) == True{} : Bool}) ->
  {Nat.is_le(C.height_cons(a,ah),C.height_cons(Bool.or(a,b),bh)) == True{} : Bool}:
  match a b ah bh:
    case False{} bv 0n bvheight: A.zero_le(C.height_cons(bv,bvheight))
    case True{} bv 0n 0n: {==}
    case True{} bv 0n 1n+p: A.zero_le(1n+p)
    case av bv 1n+p 0n:
      Empty.absurd({Nat.is_le(C.height_cons(av,1n+p),C.height_cons(Bool.or(av,bv),0n)) == True{} : Bool},A.false_true(bound))
    case av bv 1n+p 1n+q: bound

def height_or_left(+n: Nat, +a: Word(n), +b: Word(n)) ->
  {Nat.is_le(C.height(n,a),C.height(n,Word.or(n,a,b))) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match a b:
        case WCon{ah,at} WCon{bh,bt}:
          height_cons_or(ah,bh,C.height(p,at),C.height(p,Word.or(p,at,bt)),height_or_left(p,at,bt))

def or_comm(+n: Nat, +a: Word(n), +b: Word(n)) -> {Word.or(n,a,b) == Word.or(n,b,a) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match a b:
        case WCon{False{},at} WCon{False{},bt}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{False{},value},Word.or(p,at,bt),Word.or(p,bt,at),or_comm(p,at,bt))
        case WCon{False{},at} WCon{True{},bt}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{True{},value},Word.or(p,at,bt),Word.or(p,bt,at),or_comm(p,at,bt))
        case WCon{True{},at} WCon{False{},bt}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{True{},value},Word.or(p,at,bt),Word.or(p,bt,at),or_comm(p,at,bt))
        case WCon{True{},at} WCon{True{},bt}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{True{},value},Word.or(p,at,bt),Word.or(p,bt,at),or_comm(p,at,bt))

def column_height_left(+a: U32, +b: U32) -> {Nat.is_le(G.height(a),G.height(U32.or(a,b))) == True{} : Bool}:
  match a b:
    case U32{+aw} U32{+bw}:
      %Equal.sym(Nat,G.height(U32{aw}),C.column_height(U32{aw}),Height.exact(U32{aw})) : {Nat.is_le(_,G.height(U32.or(U32{aw},U32{bw}))) == True{} : Bool}
      %Equal.sym(Nat,G.height(U32.or(U32{aw},U32{bw})),C.column_height(U32.or(U32{aw},U32{bw})),Height.exact(U32.or(U32{aw},U32{bw}))) : {Nat.is_le(C.height(32n,aw),_) == True{} : Bool}
      height_or_left(32n,aw,bw)

def column_height_right(+a: U32, +b: U32) -> {Nat.is_le(G.height(b),G.height(U32.or(a,b))) == True{} : Bool}:
  match a b:
    case U32{+aw} U32{+bw}:
      %Equal.sym(Word(32n),Word.or(32n,aw,bw),Word.or(32n,bw,aw),or_comm(32n,aw,bw)) :
        {Nat.is_le(G.height(U32{bw}),G.height(U32{_})) == True{} : Bool}
      column_height_left(U32{bw},U32{aw})

def Bounds(columns: +List<U32>, +limit: Nat) -> Type:
  match columns:
    case Nil{}: Unit
    case Con{head,tail}: {Nat.is_le(G.height(head),limit) == True{} : Bool} & Bounds(tail,limit)

def fold_join(+acc: U32, +head: U32, -tail: +List<U32>, +limit: Nat,
  result: {Nat.is_le(G.height(U32.or(acc,head)),limit) == True{} : Bool} & Bounds(tail,limit)) ->
  {Nat.is_le(G.height(acc),limit) == True{} : Bool} & Bounds(Con{head,tail},limit):
  match result:
    case (+here,later):
      (A.le_trans(G.height(acc),G.height(U32.or(acc,head)),limit,column_height_left(acc,head),here),
       A.le_trans(G.height(head),G.height(U32.or(acc,head)),limit,column_height_right(acc,head),here),later)

def fold_bounds(+columns: +List<U32>, +acc: U32, +limit: Nat,
  bound: {Nat.is_le(G.height(Occupancy.or_fold(columns,acc)),limit) == True{} : Bool}) ->
  {Nat.is_le(G.height(acc),limit) == True{} : Bool} & Bounds(columns,limit):
  match columns:
    case Nil{}: (bound,Unit{})
    case Con{+head,+tail}: fold_join(acc,head,tail,limit,fold_bounds(tail,U32.or(acc,head),limit,bound))

def columns(board: G.Board) -> +List<U32>:
  G.Board{a,b,c,d,e,f,g,h,i,j} = board
  [a,b,c,d,e,f,g,h,i,j]

def board_bounds(+board: G.Board) -> Bounds(columns(board),G.height(O.rows(board))):
  match board:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      fold_bounds([b,c,d,e,f,g,h,i,j],a,G.height(O.rows(G.Board{a,b,c,d,e,f,g,h,i,j})),A.le_refl(G.height(O.rows(G.Board{a,b,c,d,e,f,g,h,i,j}))))

def WindowBounds(window: G.Window4, +limit: Nat) -> Type:
  G.Window4{a,b,c,d} = window
  {Nat.is_le(G.height(a),limit) == True{} : Bool} & {Nat.is_le(G.height(b),limit) == True{} : Bool} &
  {Nat.is_le(G.height(c),limit) == True{} : Bool} & {Nat.is_le(G.height(d),limit) == True{} : Bool}

def window_bounds(+column: Nat, +board: G.Board, +limit: Nat, bounds: Bounds(columns(board),limit)) ->
  WindowBounds(G.read_window(column,board),limit):
  match column board:
    case 0n G.Board{a,b,c,d,e,f,g,h,i,j}:
      match bounds:
        case (ha,hb,hc,hd,he,hf,hg,hh,hi,hj,end): (ha,hb,hc,hd)
    case 1n G.Board{a,b,c,d,e,f,g,h,i,j}:
      match bounds:
        case (ha,hb,hc,hd,he,hf,hg,hh,hi,hj,end): (hb,hc,hd,he)
    case 2n G.Board{a,b,c,d,e,f,g,h,i,j}:
      match bounds:
        case (ha,hb,hc,hd,he,hf,hg,hh,hi,hj,end): (hc,hd,he,hf)
    case 3n G.Board{a,b,c,d,e,f,g,h,i,j}:
      match bounds:
        case (ha,hb,hc,hd,he,hf,hg,hh,hi,hj,end): (hd,he,hf,hg)
    case 4n G.Board{a,b,c,d,e,f,g,h,i,j}:
      match bounds:
        case (ha,hb,hc,hd,he,hf,hg,hh,hi,hj,end): (he,hf,hg,hh)
    case 5n G.Board{a,b,c,d,e,f,g,h,i,j}:
      match bounds:
        case (ha,hb,hc,hd,he,hf,hg,hh,hi,hj,end): (hf,hg,hh,hi)
    case 6n G.Board{a,b,c,d,e,f,g,h,i,j}:
      match bounds:
        case (ha,hb,hc,hd,he,hf,hg,hh,hi,hj,end): (hg,hh,hi,hj)
    case 7n G.Board{a,b,c,d,e,f,g,h,i,j}:
      match bounds:
        case (ha,hb,hc,hd,he,hf,hg,hh,hi,hj,end): (hh,hi,hj,A.zero_le(limit))
    case 8n G.Board{a,b,c,d,e,f,g,h,i,j}:
      match bounds:
        case (ha,hb,hc,hd,he,hf,hg,hh,hi,hj,end): (hi,hj,A.zero_le(limit),A.zero_le(limit))
    case 9n G.Board{a,b,c,d,e,f,g,h,i,j}:
      match bounds:
        case (ha,hb,hc,hd,he,hf,hg,hh,hi,hj,end): (hj,A.zero_le(limit),A.zero_le(limit),A.zero_le(limit))
    case 10n+p G.Board{a,b,c,d,e,f,g,h,i,j}: (A.zero_le(limit),A.zero_le(limit),A.zero_le(limit),A.zero_le(limit))

def distance_lower_if(+shape: U32, +old: U32, +base: Nat, +limit: Nat, zero: Bool,
  available: {Nat.is_le(base,G.distance_if(shape,0,zero)) == True{} : Bool},
  bounded: {Nat.is_le(G.height(old),limit) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(base,limit),G.distance_if(shape,old,zero)) == True{} : Bool}:
  match zero:
    case True{}: A.le_trans(Nat.sub(base,limit),base,32n,A.sub_le(base,limit),available)
    case False{}: sub_mono(base,limit,28n+G.bottom(shape),G.height(old),available,bounded)

def distance_lower(+shape: U32, +old: U32, +base: Nat, +limit: Nat,
  available: {Nat.is_le(base,G.distance(shape,0)) == True{} : Bool},
  bounded: {Nat.is_le(G.height(old),limit) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(base,limit),G.distance(shape,old)) == True{} : Bool}:
  distance_lower_if(shape,old,base,limit,U32.is_zero(shape),available,bounded)

def lower_window(+window: G.Window4, +shape: G.Shape, +limit: Nat, bounds: WindowBounds(window,limit)) ->
  {Nat.is_le(Nat.sub(P.empty_shift(shape),limit),P.landing_shift(window,shape)) == True{} : Bool}:
  match window shape:
    case G.Window4{+a,+b,+c,+d} G.Shape{+p,+q,+r,+s,width}:
      match bounds:
        case (ha,hb,hc,hd):
          +ea = G.distance(p,0)
          +eb = G.distance(q,0)
          +ec = G.distance(r,0)
          +ed = G.distance(s,0)
          +left = Nat.min(ea,eb)
          +right = Nat.min(ec,ed)
          +base = Nat.min(left,right)
          +da = G.distance(p,a)
          +db = G.distance(q,b)
          +dc = G.distance(r,c)
          +dd = G.distance(s,d)
          A.min_lower(Nat.sub(base,limit),Nat.min(da,db),Nat.min(dc,dd),
            A.min_lower(Nat.sub(base,limit),da,db,
              distance_lower(p,a,base,limit,A.le_trans(base,left,ea,A.min_le_l(left,right),A.min_le_l(ea,eb)),ha),
              distance_lower(q,b,base,limit,A.le_trans(base,left,eb,A.min_le_l(left,right),A.min_le_r(ea,eb)),hb)),
            A.min_lower(Nat.sub(base,limit),dc,dd,
              distance_lower(r,c,base,limit,A.le_trans(base,right,ec,A.min_le_r(left,right),A.min_le_l(ec,ed)),hc),
              distance_lower(s,d,base,limit,A.le_trans(base,right,ed,A.min_le_r(left,right),A.min_le_r(ec,ed)),hd)))

def word_shuffle(+n: Nat, +a: Word(n), +b: Word(n), +c: Word(n), +d: Word(n)) ->
  {Word.or(n,Word.or(n,a,b),Word.or(n,c,d)) == Word.or(n,Word.or(n,a,c),Word.or(n,b,d)) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match a b c d:
        case WCon{ah,at} WCon{bh,bt} WCon{ch,ct} WCon{dh,dt}:
          %Equal.sym(Bool,Bool.or(Bool.or(ah,bh),Bool.or(ch,dh)),Bool.or(Bool.or(ah,ch),Bool.or(bh,dh)),Bits.or_shuffle(ah,bh,ch,dh)) :
            {WCon{_,Word.or(p,Word.or(p,at,bt),Word.or(p,ct,dt))} == Word.or(1n+p,Word.or(1n+p,WCon{ah,at},WCon{ch,ct}),Word.or(1n+p,WCon{bh,bt},WCon{dh,dt})) : Word(1n+p)}
          Equal.cong(Word(p),Word(1n+p),value => WCon{Bool.or(Bool.or(ah,ch),Bool.or(bh,dh)),value},
            Word.or(p,Word.or(p,at,bt),Word.or(p,ct,dt)),Word.or(p,Word.or(p,at,ct),Word.or(p,bt,dt)),word_shuffle(p,at,bt,ct,dt))

def column_shuffle(+a: U32, +b: U32, +c: U32, +d: U32) ->
  {U32.or(U32.or(a,b),U32.or(c,d)) == U32.or(U32.or(a,c),U32.or(b,d)) : U32}:
  match a b c d:
    case U32{aw} U32{bw} U32{cw} U32{dw}:
      Equal.cong(Word(32n),U32,value => U32{value},Word.or(32n,Word.or(32n,aw,bw),Word.or(32n,cw,dw)),Word.or(32n,Word.or(32n,aw,cw),Word.or(32n,bw,dw)),word_shuffle(32n,aw,bw,cw,dw))

type ColumnPair is Data:
  ColumnPair{left: U32, right: U32}

def lefts(pairs: +List<ColumnPair>) -> +List<U32>:
  match pairs:
    case Nil{}: []
    case Con{ColumnPair{left,right},tail}: Con{left,lefts(tail)}

def rights(pairs: +List<ColumnPair>) -> +List<U32>:
  match pairs:
    case Nil{}: []
    case Con{ColumnPair{left,right},tail}: Con{right,rights(tail)}

def unions(pairs: +List<ColumnPair>) -> +List<U32>:
  match pairs:
    case Nil{}: []
    case Con{ColumnPair{left,right},tail}: Con{U32.or(left,right),unions(tail)}

def union_fold(+pairs: +List<ColumnPair>, +a: U32, +b: U32) ->
  {Occupancy.or_fold(unions(pairs),U32.or(a,b)) == U32.or(Occupancy.or_fold(lefts(pairs),a),Occupancy.or_fold(rights(pairs),b)) : U32}:
  match pairs:
    case Nil{}: {==}
    case Con{ColumnPair{+left,+right},+tail}:
      Equal.trans(U32,Occupancy.or_fold(unions(tail),U32.or(U32.or(a,b),U32.or(left,right))),
        Occupancy.or_fold(unions(tail),U32.or(U32.or(a,left),U32.or(b,right))),
        U32.or(Occupancy.or_fold(lefts(tail),U32.or(a,left)),Occupancy.or_fold(rights(tail),U32.or(b,right))),
        Equal.cong(U32,U32,value => Occupancy.or_fold(unions(tail),value),U32.or(U32.or(a,b),U32.or(left,right)),
          U32.or(U32.or(a,left),U32.or(b,right)),column_shuffle(a,b,left,right)),union_fold(tail,U32.or(a,left),U32.or(b,right)))

def rows_union(+left: G.Board, +right: G.Board) -> {O.rows(P.or_board(left,right)) == U32.or(O.rows(left),O.rows(right)) : U32}:
  match left right:
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y}:
      union_fold([ColumnPair{b,q},ColumnPair{c,r},ColumnPair{d,s},ColumnPair{e,t},ColumnPair{f,u},ColumnPair{g,v},ColumnPair{h,w},ColumnPair{i,x},ColumnPair{j,y}],a,p)

def window_rows(window: G.Window4) -> U32:
  G.Window4{a,b,c,d} = window
  U32.or(U32.or(U32.or(a,b),c),d)

def shape_rows(shape: G.Shape) -> U32:
  G.Shape{a,b,c,d,width} = shape
  U32.or(U32.or(U32.or(G.packed_cells(a),G.packed_cells(b)),G.packed_cells(c)),G.packed_cells(d))

def shifted_rows(+shape: G.Shape, +shift: Nat) ->
  {window_rows(P.sprite_window(shape,shift)) == U32.shrn(shape_rows(shape),shift) : U32}:
  match shape:
    case G.Shape{+p,+q,+r,+s,width}:
      %Equal.sym(U32,U32.shrn(U32.or(U32.or(U32.or(G.packed_cells(p),G.packed_cells(q)),G.packed_cells(r)),G.packed_cells(s)),shift),U32.or(U32.shrn(U32.or(U32.or(G.packed_cells(p),G.packed_cells(q)),G.packed_cells(r)),shift),U32.shrn(G.packed_cells(s),shift)),Bits.u32_shrn_or(shift,U32.or(U32.or(G.packed_cells(p),G.packed_cells(q)),G.packed_cells(r)),G.packed_cells(s))) :
        {window_rows(P.sprite_window(G.Shape{p,q,r,s,width},shift)) == _ : U32}
      %Equal.sym(U32,U32.shrn(U32.or(U32.or(G.packed_cells(p),G.packed_cells(q)),G.packed_cells(r)),shift),U32.or(U32.shrn(U32.or(G.packed_cells(p),G.packed_cells(q)),shift),U32.shrn(G.packed_cells(r),shift)),Bits.u32_shrn_or(shift,U32.or(G.packed_cells(p),G.packed_cells(q)),G.packed_cells(r))) :
        {window_rows(P.sprite_window(G.Shape{p,q,r,s,width},shift)) == U32.or(_,U32.shrn(G.packed_cells(s),shift)) : U32}
      %Equal.sym(U32,U32.shrn(U32.or(G.packed_cells(p),G.packed_cells(q)),shift),U32.or(U32.shrn(G.packed_cells(p),shift),U32.shrn(G.packed_cells(q),shift)),Bits.u32_shrn_or(shift,G.packed_cells(p),G.packed_cells(q))) :
        {window_rows(P.sprite_window(G.Shape{p,q,r,s,width},shift)) == U32.or(U32.or(_,U32.shrn(G.packed_cells(r),shift)),U32.shrn(G.packed_cells(s),shift)) : U32}
      {==}

def zero_left(+column: U32) -> {U32.or(0,column) == column : U32}:
  match column:
    case U32{+word}:
      Equal.trans(U32,U32.or(0,U32{word}),U32.or(U32{word},0),U32{word},
        Equal.cong(Word(32n),U32,value => U32{value},Word.or(32n,Word.zero(32n),word),Word.or(32n,word,Word.zero(32n)),or_comm(32n,Word.zero(32n),word)),Merge.column_zero(U32{word}))

def or_cong(+a: U32, +aa: U32, +b: U32, +bb: U32, left: {a == aa : U32}, right: {b == bb : U32}) ->
  {U32.or(a,b) == U32.or(aa,bb) : U32}:
  Equal.trans(U32,U32.or(a,b),U32.or(aa,b),U32.or(aa,bb),
    Equal.cong(U32,U32,value => U32.or(value,b),a,aa,left),Equal.cong(U32,U32,value => U32.or(aa,value),b,bb,right))

def sparse_rows(+column: Nat, +window: G.Window4, fits: P.FitsWindow(column,window)) ->
  {O.rows(G.put_window(column,G.empty(),window)) == window_rows(window) : U32}:
  match column window:
    case 0n G.Window4{+a,+b,+c,+d}:
      Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),0),0),0),0),0),U32.or(U32.or(U32.or(a,b),c),d),U32.or(U32.or(U32.or(a,b),c),d),Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),0),0),0),0),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),0),0),0),0),U32.or(U32.or(U32.or(a,b),c),d),0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),0),0),0),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),0),0),0),U32.or(U32.or(U32.or(a,b),c),d),0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),0),0),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),0),0),U32.or(U32.or(U32.or(a,b),c),d),0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),0),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),0),U32.or(U32.or(U32.or(a,b),c),d),0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),{==},Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),Equal.sym(U32,U32.or(U32.or(U32.or(a,b),c),d),U32.or(U32.or(U32.or(a,b),c),d),{==}))
    case 1n G.Window4{+a,+b,+c,+d}:
      Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,a),b),c),d),0),0),0),0),0),U32.or(U32.or(U32.or(a,b),c),d),U32.or(U32.or(U32.or(a,b),c),d),Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,a),b),c),d),0),0),0),0),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,a),b),c),d),0),0),0),0),U32.or(U32.or(U32.or(a,b),c),d),0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,a),b),c),d),0),0),0),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,a),b),c),d),0),0),0),U32.or(U32.or(U32.or(a,b),c),d),0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,a),b),c),d),0),0),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,a),b),c),d),0),0),U32.or(U32.or(U32.or(a,b),c),d),0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,a),b),c),d),0),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(0,a),b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(0,a),b),c),d),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(0,a),b),c),d),U32.or(U32.or(U32.or(a,b),c),d),0,0,or_cong(U32.or(U32.or(U32.or(0,a),b),c),U32.or(U32.or(a,b),c),d,d,or_cong(U32.or(U32.or(0,a),b),U32.or(a,b),c,c,or_cong(U32.or(0,a),a,b,b,Equal.trans(U32,U32.or(0,a),U32.or(0,a),a,{==},zero_left(a)),{==}),{==}),{==}),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),Equal.sym(U32,U32.or(U32.or(U32.or(a,b),c),d),U32.or(U32.or(U32.or(a,b),c),d),{==}))
    case 2n G.Window4{+a,+b,+c,+d}:
      Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),a),b),c),d),0),0),0),0),U32.or(U32.or(U32.or(a,b),c),d),U32.or(U32.or(U32.or(a,b),c),d),Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),a),b),c),d),0),0),0),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),a),b),c),d),0),0),0),U32.or(U32.or(U32.or(a,b),c),d),0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),a),b),c),d),0),0),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),a),b),c),d),0),0),U32.or(U32.or(U32.or(a,b),c),d),0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),a),b),c),d),0),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),a),b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),a),b),c),d),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),a),b),c),d),U32.or(U32.or(U32.or(a,b),c),d),0,0,or_cong(U32.or(U32.or(U32.or(U32.or(0,0),a),b),c),U32.or(U32.or(a,b),c),d,d,or_cong(U32.or(U32.or(U32.or(0,0),a),b),U32.or(a,b),c,c,or_cong(U32.or(U32.or(0,0),a),a,b,b,Equal.trans(U32,U32.or(U32.or(0,0),a),U32.or(0,a),a,or_cong(U32.or(0,0),0,a,a,Equal.trans(U32,U32.or(0,0),U32.or(0,0),0,{==},zero_left(0)),{==}),zero_left(a)),{==}),{==}),{==}),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),Equal.sym(U32,U32.or(U32.or(U32.or(a,b),c),d),U32.or(U32.or(U32.or(a,b),c),d),{==}))
    case 3n G.Window4{+a,+b,+c,+d}:
      Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),a),b),c),d),0),0),0),U32.or(U32.or(U32.or(a,b),c),d),U32.or(U32.or(U32.or(a,b),c),d),Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),a),b),c),d),0),0),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),a),b),c),d),0),0),U32.or(U32.or(U32.or(a,b),c),d),0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),a),b),c),d),0),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),a),b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),a),b),c),d),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),a),b),c),d),U32.or(U32.or(U32.or(a,b),c),d),0,0,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),a),b),c),U32.or(U32.or(a,b),c),d,d,or_cong(U32.or(U32.or(U32.or(U32.or(0,0),0),a),b),U32.or(a,b),c,c,or_cong(U32.or(U32.or(U32.or(0,0),0),a),a,b,b,Equal.trans(U32,U32.or(U32.or(U32.or(0,0),0),a),U32.or(0,a),a,or_cong(U32.or(U32.or(0,0),0),0,a,a,Equal.trans(U32,U32.or(U32.or(0,0),0),U32.or(0,0),0,or_cong(U32.or(0,0),0,0,0,Equal.trans(U32,U32.or(0,0),U32.or(0,0),0,{==},zero_left(0)),{==}),zero_left(0)),{==}),zero_left(a)),{==}),{==}),{==}),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),Equal.sym(U32,U32.or(U32.or(U32.or(a,b),c),d),U32.or(U32.or(U32.or(a,b),c),d),{==}))
    case 4n G.Window4{+a,+b,+c,+d}:
      Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),a),b),c),d),0),0),U32.or(U32.or(U32.or(a,b),c),d),U32.or(U32.or(U32.or(a,b),c),d),Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),a),b),c),d),0),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),a),b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),a),b),c),d),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),a),b),c),d),U32.or(U32.or(U32.or(a,b),c),d),0,0,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),a),b),c),U32.or(U32.or(a,b),c),d,d,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),a),b),U32.or(a,b),c,c,or_cong(U32.or(U32.or(U32.or(U32.or(0,0),0),0),a),a,b,b,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(0,0),0),0),a),U32.or(0,a),a,or_cong(U32.or(U32.or(U32.or(0,0),0),0),0,a,a,Equal.trans(U32,U32.or(U32.or(U32.or(0,0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(0,0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(0,0),0),U32.or(0,0),0,or_cong(U32.or(0,0),0,0,0,Equal.trans(U32,U32.or(0,0),U32.or(0,0),0,{==},zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(a)),{==}),{==}),{==}),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),Equal.sym(U32,U32.or(U32.or(U32.or(a,b),c),d),U32.or(U32.or(U32.or(a,b),c),d),{==}))
    case 5n G.Window4{+a,+b,+c,+d}:
      Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),a),b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),U32.or(U32.or(U32.or(a,b),c),d),Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),a),b),c),d),0),U32.or(U32.or(U32.or(U32.or(a,b),c),d),0),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),a),b),c),d),U32.or(U32.or(U32.or(a,b),c),d),0,0,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),a),b),c),U32.or(U32.or(a,b),c),d,d,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),a),b),U32.or(a,b),c,c,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),a),a,b,b,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),a),U32.or(0,a),a,or_cong(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0,a,a,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(U32.or(0,0),0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(U32.or(0,0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(0,0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(0,0),0),U32.or(0,0),0,or_cong(U32.or(0,0),0,0,0,Equal.trans(U32,U32.or(0,0),U32.or(0,0),0,{==},zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(a)),{==}),{==}),{==}),{==}),Merge.column_zero(U32.or(U32.or(U32.or(a,b),c),d))),Equal.sym(U32,U32.or(U32.or(U32.or(a,b),c),d),U32.or(U32.or(U32.or(a,b),c),d),{==}))
    case 6n G.Window4{+a,+b,+c,+d}:
      Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),a),b),c),d),U32.or(U32.or(U32.or(a,b),c),d),U32.or(U32.or(U32.or(a,b),c),d),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),a),b),c),U32.or(U32.or(a,b),c),d,d,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),a),b),U32.or(a,b),c,c,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),a),a,b,b,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),a),U32.or(0,a),a,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0,a,a,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(U32.or(0,0),0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(U32.or(0,0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(0,0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(0,0),0),U32.or(0,0),0,or_cong(U32.or(0,0),0,0,0,Equal.trans(U32,U32.or(0,0),U32.or(0,0),0,{==},zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(a)),{==}),{==}),{==}),Equal.sym(U32,U32.or(U32.or(U32.or(a,b),c),d),U32.or(U32.or(U32.or(a,b),c),d),{==}))
    case 7n G.Window4{+a,+b,+c,+d}:
      %Equal.sym(U32,d,0,fits) : {O.rows(G.put_window(7n,G.empty(),G.Window4{a,b,c,_})) == window_rows(G.Window4{a,b,c,_}) : U32}
      Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),a),b),c),U32.or(U32.or(a,b),c),U32.or(U32.or(U32.or(a,b),c),0),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),a),b),U32.or(a,b),c,c,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),a),a,b,b,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),a),U32.or(0,a),a,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),0,a,a,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(U32.or(0,0),0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(U32.or(0,0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(0,0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(0,0),0),U32.or(0,0),0,or_cong(U32.or(0,0),0,0,0,Equal.trans(U32,U32.or(0,0),U32.or(0,0),0,{==},zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(a)),{==}),{==}),Equal.sym(U32,U32.or(U32.or(U32.or(a,b),c),0),U32.or(U32.or(a,b),c),Equal.trans(U32,U32.or(U32.or(U32.or(a,b),c),0),U32.or(U32.or(U32.or(a,b),c),0),U32.or(U32.or(a,b),c),{==},Merge.column_zero(U32.or(U32.or(a,b),c)))))
    case 8n G.Window4{+a,+b,+c,+d}:
      (ec,ed) = fits
      %Equal.sym(U32,c,0,ec) : {O.rows(G.put_window(8n,G.empty(),G.Window4{a,b,_,d})) == window_rows(G.Window4{a,b,_,d}) : U32}
      %Equal.sym(U32,d,0,ed) : {O.rows(G.put_window(8n,G.empty(),G.Window4{a,b,0,_})) == window_rows(G.Window4{a,b,0,_}) : U32}
      Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),0),a),b),U32.or(a,b),U32.or(U32.or(U32.or(a,b),0),0),or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),0),a),a,b,b,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),0),a),U32.or(0,a),a,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),0),0,a,a,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(U32.or(0,0),0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(U32.or(0,0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(0,0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(0,0),0),U32.or(0,0),0,or_cong(U32.or(0,0),0,0,0,Equal.trans(U32,U32.or(0,0),U32.or(0,0),0,{==},zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(a)),{==}),Equal.sym(U32,U32.or(U32.or(U32.or(a,b),0),0),U32.or(a,b),Equal.trans(U32,U32.or(U32.or(U32.or(a,b),0),0),U32.or(U32.or(a,b),0),U32.or(a,b),or_cong(U32.or(U32.or(a,b),0),U32.or(a,b),0,0,Equal.trans(U32,U32.or(U32.or(a,b),0),U32.or(U32.or(a,b),0),U32.or(a,b),{==},Merge.column_zero(U32.or(a,b))),{==}),Merge.column_zero(U32.or(a,b)))))
    case 9n G.Window4{+a,+b,+c,+d}:
      (eb,ec,ed) = fits
      %Equal.sym(U32,b,0,eb) : {O.rows(G.put_window(9n,G.empty(),G.Window4{a,_,c,d})) == window_rows(G.Window4{a,_,c,d}) : U32}
      %Equal.sym(U32,c,0,ec) : {O.rows(G.put_window(9n,G.empty(),G.Window4{a,0,_,d})) == window_rows(G.Window4{a,0,_,d}) : U32}
      %Equal.sym(U32,d,0,ed) : {O.rows(G.put_window(9n,G.empty(),G.Window4{a,0,0,_})) == window_rows(G.Window4{a,0,0,_}) : U32}
      Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),0),0),a),a,U32.or(U32.or(U32.or(a,0),0),0),Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),0),0),a),U32.or(0,a),a,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),0),0),0,a,a,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(U32.or(U32.or(0,0),0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(U32.or(0,0),0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(U32.or(0,0),0),0),U32.or(0,0),0,or_cong(U32.or(U32.or(0,0),0),0,0,0,Equal.trans(U32,U32.or(U32.or(0,0),0),U32.or(0,0),0,or_cong(U32.or(0,0),0,0,0,Equal.trans(U32,U32.or(0,0),U32.or(0,0),0,{==},zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(0)),{==}),zero_left(a)),Equal.sym(U32,U32.or(U32.or(U32.or(a,0),0),0),a,Equal.trans(U32,U32.or(U32.or(U32.or(a,0),0),0),U32.or(a,0),a,or_cong(U32.or(U32.or(a,0),0),a,0,0,Equal.trans(U32,U32.or(U32.or(a,0),0),U32.or(a,0),a,or_cong(U32.or(a,0),a,0,0,Equal.trans(U32,U32.or(a,0),U32.or(a,0),a,{==},Merge.column_zero(a)),{==}),Merge.column_zero(a)),{==}),Merge.column_zero(a))))
    case 10n+p G.Window4{+a,+b,+c,+d}:
      (ea,eb,ec,ed) = fits
      %Equal.sym(U32,a,0,ea) : {O.rows(G.put_window(10n+p,G.empty(),G.Window4{_,b,c,d})) == window_rows(G.Window4{_,b,c,d}) : U32}
      %Equal.sym(U32,b,0,eb) : {O.rows(G.put_window(10n+p,G.empty(),G.Window4{0,_,c,d})) == window_rows(G.Window4{0,_,c,d}) : U32}
      %Equal.sym(U32,c,0,ec) : {O.rows(G.put_window(10n+p,G.empty(),G.Window4{0,0,_,d})) == window_rows(G.Window4{0,0,_,d}) : U32}
      %Equal.sym(U32,d,0,ed) : {O.rows(G.put_window(10n+p,G.empty(),G.Window4{0,0,0,_})) == window_rows(G.Window4{0,0,0,_}) : U32}
      {==}

def span_1(+shift: Nat, upper: {Nat.is_le(shift,31n) == True{} : Bool}) ->
  {U32.shrn(2147483648,shift) == U32{span(32n,Nat.sub(31n,shift),1n)} : U32}:
  match shift:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n: {==}
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n: {==}
    case 30n: {==}
    case 31n: {==}
    case 32n+p: Empty.absurd({U32.shrn(2147483648,shift) == U32{span(32n,Nat.sub(31n,shift),1n)} : U32},A.false_true(upper))

def span_2(+shift: Nat, upper: {Nat.is_le(shift,30n) == True{} : Bool}) ->
  {U32.shrn(3221225472,shift) == U32{span(32n,Nat.sub(30n,shift),2n)} : U32}:
  match shift:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n: {==}
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n: {==}
    case 30n: {==}
    case 31n+p: Empty.absurd({U32.shrn(3221225472,shift) == U32{span(32n,Nat.sub(30n,shift),2n)} : U32},A.false_true(upper))

def span_3(+shift: Nat, upper: {Nat.is_le(shift,29n) == True{} : Bool}) ->
  {U32.shrn(3758096384,shift) == U32{span(32n,Nat.sub(29n,shift),3n)} : U32}:
  match shift:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n: {==}
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n: {==}
    case 30n+p: Empty.absurd({U32.shrn(3758096384,shift) == U32{span(32n,Nat.sub(29n,shift),3n)} : U32},A.false_true(upper))

def span_4(+shift: Nat, upper: {Nat.is_le(shift,28n) == True{} : Bool}) ->
  {U32.shrn(4026531840,shift) == U32{span(32n,Nat.sub(28n,shift),4n)} : U32}:
  match shift:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n: {==}
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n+p: Empty.absurd({U32.shrn(4026531840,shift) == U32{span(32n,Nat.sub(28n,shift),4n)} : U32},A.false_true(upper))

def canonical_span(+piece: G.Piece, +rotation: G.Rotation, +shift: Nat,
  upper: {Nat.is_le(shift,P.empty_shift(G.shape(piece,rotation))) == True{} : Bool}) ->
  {U32.shrn(shape_rows(G.shape(piece,rotation)),shift) == U32{span(32n,Nat.sub(P.empty_shift(G.shape(piece,rotation)),shift),Nat.sub(32n,P.empty_shift(G.shape(piece,rotation))))} : U32}:
  match piece rotation:
    case G.O{} _: span_2(shift,upper)
    case G.I{} G.R0{}: span_1(shift,upper)
    case G.I{} G.R90{}: span_4(shift,upper)
    case G.I{} G.R180{}: span_1(shift,upper)
    case G.I{} G.R270{}: span_4(shift,upper)
    case G.S{} G.R0{}: span_2(shift,upper)
    case G.S{} G.R90{}: span_3(shift,upper)
    case G.S{} G.R180{}: span_2(shift,upper)
    case G.S{} G.R270{}: span_3(shift,upper)
    case G.Z{} G.R0{}: span_2(shift,upper)
    case G.Z{} G.R90{}: span_3(shift,upper)
    case G.Z{} G.R180{}: span_2(shift,upper)
    case G.Z{} G.R270{}: span_3(shift,upper)
    case G.T{} G.R0{}: span_2(shift,upper)
    case G.T{} G.R90{}: span_3(shift,upper)
    case G.T{} G.R180{}: span_2(shift,upper)
    case G.T{} G.R270{}: span_3(shift,upper)
    case G.L{} G.R0{}: span_2(shift,upper)
    case G.L{} G.R90{}: span_3(shift,upper)
    case G.L{} G.R180{}: span_2(shift,upper)
    case G.L{} G.R270{}: span_3(shift,upper)
    case G.J{} G.R0{}: span_2(shift,upper)
    case G.J{} G.R90{}: span_3(shift,upper)
    case G.J{} G.R180{}: span_2(shift,upper)
    case G.J{} G.R270{}: span_3(shift,upper)

def sprite_span(+piece: G.Piece, +rotation: G.Rotation, +column: Nat, +shift: Nat,
  fits: {Nat.is_le(column,Nat.sub(10n,P.shape_width(G.shape(piece,rotation)))) == True{} : Bool},
  upper: {Nat.is_le(shift,P.empty_shift(G.shape(piece,rotation))) == True{} : Bool}) ->
  {O.rows(P.sprite_board(G.shape(piece,rotation),column,shift)) == U32{span(32n,Nat.sub(P.empty_shift(G.shape(piece,rotation)),shift),Nat.sub(32n,P.empty_shift(G.shape(piece,rotation))))} : U32}:
  Equal.trans(U32,O.rows(P.sprite_board(G.shape(piece,rotation),column,shift)),window_rows(P.sprite_window(G.shape(piece,rotation),shift)),
    U32{span(32n,Nat.sub(P.empty_shift(G.shape(piece,rotation)),shift),Nat.sub(32n,P.empty_shift(G.shape(piece,rotation))))},
    sparse_rows(column,P.sprite_window(G.shape(piece,rotation),shift),Horizontal.canonical_fit(piece,rotation,column,shift,fits)),
    Equal.trans(U32,window_rows(P.sprite_window(G.shape(piece,rotation),shift)),U32.shrn(shape_rows(G.shape(piece,rotation)),shift),
      U32{span(32n,Nat.sub(P.empty_shift(G.shape(piece,rotation)),shift),Nat.sub(32n,P.empty_shift(G.shape(piece,rotation))))},
      shifted_rows(G.shape(piece,rotation),shift),canonical_span(piece,rotation,shift,upper)))

def join_span(+mask: U32, +base: Nat, +size: Nat, +shift: Nat,
  prefix: {S.column_prefix(mask) == True{} : Bool}, lower: {Nat.is_le(Nat.sub(base,G.height(mask)),shift) == True{} : Bool}) ->
  {S.column_prefix(U32.or(mask,U32{span(32n,Nat.sub(base,shift),size)})) == True{} : Bool}:
  match mask:
    case U32{+word}:
      prefix_span(32n,word,Nat.sub(base,shift),size,prefix,
        Equal.trans(Bool,Nat.is_le(Nat.sub(base,shift),C.column_height(U32{word})),Nat.is_le(Nat.sub(base,shift),G.height(U32{word})),True{},
          Equal.cong(Nat,Bool,value => Nat.is_le(Nat.sub(base,shift),value),C.column_height(U32{word}),G.height(U32{word}),Equal.sym(Nat,G.height(U32{word}),C.column_height(U32{word}),Height.exact(U32{word}))),
          sub_flip(base,G.height(U32{word}),shift,lower)))

def packed_merge(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  packed: {O.packed(board) == True{} : Bool},
  fits: {Nat.is_le(column,Nat.sub(10n,P.shape_width(G.shape(piece,rotation)))) == True{} : Bool}) ->
  {O.packed(G.merge(board,G.shape(piece,rotation),column)) == True{} : Bool}:
  +shape = G.shape(piece,rotation)
  +window = G.read_window(column,board)
  +shift = P.landing_shift(window,shape)
  +sprite = P.sprite_board(shape,column,shift)
  +mask = O.rows(board)
  %Equal.sym(G.Board,G.merge(board,shape,column),P.or_board(board,sprite),Merge.actual(board,shape,column)) :
    {O.packed(_) == True{} : Bool}
  %Equal.sym(U32,O.rows(P.or_board(board,sprite)),U32.or(mask,O.rows(sprite)),rows_union(board,sprite)) :
    {S.column_prefix(_) == True{} : Bool}
  %Equal.sym(U32,O.rows(sprite),U32{span(32n,Nat.sub(P.empty_shift(shape),shift),Nat.sub(32n,P.empty_shift(shape)))},
    sprite_span(piece,rotation,column,shift,fits,Shift.upper(window,shape))) :
    {S.column_prefix(U32.or(mask,_)) == True{} : Bool}
  join_span(mask,P.empty_shift(shape),Nat.sub(32n,P.empty_shift(shape)),shift,packed,
    lower_window(window,shape,G.height(mask),window_bounds(column,board,G.height(mask),board_bounds(board))))

# Conditional postcondition: failures have no successor board to preserve.
def OutcomePacked(outcome: G.Outcome) -> Type:
  match outcome:
    case G.Invalid{}: Unit
    case G.TopOut{}: Unit
    case G.Played{G.State{board,remaining},lines}: {O.packed(board) == True{} : Bool}

def finish_if(+board: G.Board, remaining: U32, count: Nat, lost: Bool,
  packed: {O.packed(board) == True{} : Bool}) -> OutcomePacked(G.finish_if(board,remaining,count,lost)):
  match lost:
    case False{}: packed
    case True{}: Unit{}

def finish(remaining: U32, cleared: G.Board & Nat,
  packed: {O.packed(O.result(cleared)) == True{} : Bool}) -> OutcomePacked(G.finish(remaining,cleared)):
  match cleared:
    case (+board,count): finish_if(board,remaining,count,G.is_lost(board),packed)

def MergeWhenFits(+board: G.Board, +shape: G.Shape, +column: Nat) -> Type:
  {Nat.is_le(column,Nat.sub(10n,P.shape_width(shape))) == True{} : Bool} ->
  {O.packed(G.merge(board,shape,column)) == True{} : Bool}

def play_if(+board: G.Board, remaining: U32, +shape: G.Shape, +column: Nat, valid: Bool,
  merged: MergeWhenFits(board,shape,column), aligned: {valid == Nat.is_le(column,Nat.sub(10n,P.shape_width(shape))) : Bool}) ->
  OutcomePacked(G.play_if(board,remaining,shape,column,valid)):
  match valid:
    case False{}: Unit{}
    case True{}:
      +placed = G.merge(board,shape,column)
      +mask = G.full_rows(placed)
      finish(remaining,G.clear(4n,mask,placed,0n,U32.is_zero(mask)),
        Occupancy.packed_clear(4n,mask,placed,0n,U32.is_zero(mask),
          merged(Equal.sym(Bool,True{},Nat.is_le(column,Nat.sub(10n,P.shape_width(shape))),aligned))))

def play_shape(+board: G.Board, remaining: U32, +shape: G.Shape, +column: Nat,
  merged: MergeWhenFits(board,shape,column)) -> OutcomePacked(G.play_shape(board,remaining,shape,column)):
  match shape:
    case G.Shape{a,b,c,d,+width}:
      play_if(board,remaining,G.Shape{a,b,c,d,width},column,Nat.is_le(column,Nat.sub(10n,width)),merged,{==})

def play(+board: G.Board, remaining: U32, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  packed: {O.packed(board) == True{} : Bool}) -> OutcomePacked(G.play(G.Turn{board,remaining,piece},rotation,column)):
  play_shape(board,remaining,G.shape(piece,rotation),column,fits => packed_merge(board,piece,rotation,column,packed,fits))

def transfer(+outcome: G.Outcome, +next: G.State, +lines: Nat,
  accepted: {outcome == G.Played{next,lines} : G.Outcome}, packed: OutcomePacked(outcome)) ->
  {O.packed(R.state_board(next)) == True{} : Bool}:
  match next:
    case G.State{board,remaining}:
      %accepted : OutcomePacked(_)
      packed

def successful(+board: G.Board, +remaining: U32, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  packed: {O.packed(board) == True{} : Bool},
  accepted: {G.play(G.Turn{board,remaining,piece},rotation,column) == G.Played{next,lines} : G.Outcome}) ->
  {O.packed(R.state_board(next)) == True{} : Bool}:
  transfer(G.play(G.Turn{board,remaining,piece},rotation,column),next,lines,accepted,play(board,remaining,piece,rotation,column,packed))

def on_draw(+board: G.Board, +drawn: Maybe<&2, G.Turn>, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  packed: {O.packed(board) == True{} : Bool}, effect: GameHistory.DrawBoard(board,drawn),
  accepted: {R.play_draw(drawn,rotation,column) == G.Played{next,lines} : G.Outcome}) ->
  {O.packed(R.state_board(next)) == True{} : Bool}:
  match drawn:
    case None{}:
      Empty.absurd({O.packed(R.state_board(next)) == True{} : Bool},
        A.false_true(Equal.cong(G.Outcome,Bool,value => GameHistory.played(value),G.Invalid{},G.Played{next,lines},accepted)))
    case Some{G.Turn{+actual,+remaining,+piece}}:
      successful(actual,remaining,piece,rotation,column,next,lines,
        Equal.trans(Bool,O.packed(actual),O.packed(board),True{},Equal.cong(G.Board,Bool,value => O.packed(value),actual,board,effect),packed),accepted)

def step(+start: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  packed: {O.packed(R.state_board(start)) == True{} : Bool},
  accepted: {R.play_draw(G.draw(start,piece),rotation,column) == G.Played{next,lines} : G.Outcome}) ->
  {O.packed(R.state_board(next)) == True{} : Bool}:
  match start:
    case G.State{+board,+remaining}:
      on_draw(board,G.draw(G.State{board,remaining},piece),rotation,column,next,lines,packed,
        GameHistory.draw_board(board,piece,G.draw(G.State{board,remaining},piece),Bag.draw_effect(board,remaining,piece)),accepted)

def preserve(+records: +List<H.PlayRecord>, +start: G.State, +end: G.State,
  packed: {O.packed(R.state_board(start)) == True{} : Bool}, history: H.GameHistory(records,start,end)) ->
  {O.packed(R.state_board(end)) == True{} : Bool}:
  match records:
    case Nil{}:
      %history : {O.packed(R.state_board(_)) == True{} : Bool}
      packed
    case Con{H.PlayRecord{+piece,+rotation,+column,+next,+lines},+tail}:
      (accepted,rest) = history
      preserve(tail,next,end,step(start,piece,rotation,column,next,lines,packed,accepted),rest)
