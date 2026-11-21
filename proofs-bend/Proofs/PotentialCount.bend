import Base
import ../Tetris/Game.bend as G
import ../Rules/Placement.bend as Placement
import ./PotentialLanding.bend as Landing
import ../Rules/Cells.bend as C
import ../Rules/Potential.bend as P
import ./Potential.bend as Potential
import ./PotentialOrder.bend as Order
import ./Subset.bend as Subset
import ./Arithmetic.bend as A
import ./Addition.bend as Addition

def add_left(+offset: Nat, +left: Nat, +right: Nat,
  bound: {Nat.is_le(left,right) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(offset,left),Nat.add(offset,right)) == True{} : Bool}:
  match offset:
    case 0n: bound
    case 1n+p: add_left(p,left,right,bound)

def add_right(+left: Nat, +right: Nat, +offset: Nat,
  bound: {Nat.is_le(left,right) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(left,offset),Nat.add(right,offset)) == True{} : Bool}:
  %Equal.sym(Nat,Nat.add(left,offset),Nat.add(offset,left),A.add_comm(left,offset)) :
    {Nat.is_le(_,Nat.add(right,offset)) == True{} : Bool}
  %Equal.sym(Nat,Nat.add(right,offset),Nat.add(offset,right),A.add_comm(right,offset)) :
    {Nat.is_le(Nat.add(offset,left),_) == True{} : Bool}
  add_left(offset,left,right,bound)

def add_both(+a: Nat, +b: Nat, +c: Nat, +d: Nat,
  first: {Nat.is_le(a,b) == True{} : Bool}, second: {Nat.is_le(c,d) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(a,c),Nat.add(b,d)) == True{} : Bool}:
  A.le_trans(Nat.add(a,c),Nat.add(b,c),Nat.add(b,d),add_right(a,b,c,first),add_left(b,c,d,second))

def join_bounds(+a: Nat, +b: Nat, +c: Nat, +d: Nat, +e: Nat, +f: Nat,
  first: {Nat.is_le(a,Nat.add(b,c)) == True{} : Bool},
  rest: {Nat.is_le(d,Nat.add(e,f)) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(a,d),Nat.add(Nat.add(b,e),Nat.add(c,f))) == True{} : Bool}:
  %Addition.regroup(b,c,e,f) : {Nat.is_le(Nat.add(a,d),_) == True{} : Bool}
  add_both(a,Nat.add(b,c),d,Nat.add(e,f),first,rest)

def count_cons(+n: Nat, +head: Bool, +tail: Word(n)) ->
  {C.count(1n+n,WCon{head,tail}) == Nat.add(C.weight(head),C.count(n,tail)) : Nat}:
  match head:
    case False{}: {==}
    case True{}: {==}

def head_gap(+old_mask: Bool, +new_mask: Bool, +old: Bool, +added: Bool,
  subset: {Bool.and(old_mask,Bool.not(new_mask)) == False{} : Bool}) ->
  {Nat.is_le(C.weight(Bool.and(old_mask,Bool.not(old))),
    Nat.add(C.weight(Bool.and(new_mask,Bool.not(Bool.or(old,added)))),C.weight(added))) == True{} : Bool}:
  match old_mask new_mask old added:
    case False{} nm o s:
      A.zero_le(Nat.add(C.weight(Bool.and(nm,Bool.not(Bool.or(o,s)))),C.weight(s)))
    case True{} False{} o s:
      Empty.absurd({Nat.is_le(C.weight(Bool.not(o)),C.weight(s)) == True{} : Bool},
        A.false_true(Equal.sym(Bool,True{},False{},subset)))
    case True{} True{} True{} s: A.zero_le(C.weight(s))
    case True{} True{} False{} False{}: {==}
    case True{} True{} False{} True{}: {==}

def gaps(+n: Nat, +old_mask: Word(n), +new_mask: Word(n), +old: Word(n), +added: Word(n),
  +subset: Order.Included(n,old_mask,new_mask)) ->
  {Nat.is_le(Potential.missing_bits(n,old_mask,old),
    Nat.add(Potential.missing_bits(n,new_mask,Word.or(n,old,added)),C.count(n,added))) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match old_mask new_mask old added:
        case WCon{+ah,+at} WCon{+bh,+bt} WCon{+oh,+ot} WCon{+sh,+st}:
          +left_head = Bool.and(ah,Bool.not(oh))
          +right_head = Bool.and(bh,Bool.not(Bool.or(oh,sh)))
          +before = Potential.missing_bits(p,at,ot)
          +after = Potential.missing_bits(p,bt,Word.or(p,ot,st))
          +extra = C.count(p,st)
          %Equal.sym(Nat,C.count(1n+p,WCon{left_head,Word.and(p,at,Word.not(p,ot))}),Nat.add(C.weight(left_head),before),
            count_cons(p,left_head,Word.and(p,at,Word.not(p,ot)))) :
            {Nat.is_le(_,Nat.add(Potential.missing_bits(1n+p,WCon{bh,bt},Word.or(1n+p,WCon{oh,ot},WCon{sh,st})),C.count(1n+p,WCon{sh,st}))) == True{} : Bool}
          %Equal.sym(Nat,C.count(1n+p,WCon{right_head,Word.and(p,bt,Word.not(p,Word.or(p,ot,st)))}),Nat.add(C.weight(right_head),after),
            count_cons(p,right_head,Word.and(p,bt,Word.not(p,Word.or(p,ot,st))))) :
            {Nat.is_le(Nat.add(C.weight(left_head),before),Nat.add(_,C.count(1n+p,WCon{sh,st}))) == True{} : Bool}
          %Equal.sym(Nat,C.count(1n+p,WCon{sh,st}),Nat.add(C.weight(sh),extra),count_cons(p,sh,st)) :
            {Nat.is_le(Nat.add(C.weight(left_head),before),Nat.add(Nat.add(C.weight(right_head),after),_)) == True{} : Bool}
          join_bounds(C.weight(left_head),C.weight(right_head),C.weight(sh),before,after,extra,
            head_gap(ah,bh,oh,sh,
              Equal.cong(Word(1n+p),Bool,value => C.bit(1n+p,value,0n),
                Word.and(1n+p,WCon{ah,at},Word.not(1n+p,WCon{bh,bt})),Word.zero(1n+p),subset)),
            gaps(p,at,bt,ot,st,
              Equal.cong(Word(1n+p),Word(p),value => Subset.tail(p,value),
                Word.and(1n+p,WCon{ah,at},Word.not(1n+p,WCon{bh,bt})),Word.zero(1n+p),subset)))

def column_gaps(+old_mask: U32, +new_mask: U32, +old: U32, +added: U32,
  subset: {U32.and(old_mask,U32.not(new_mask)) == 0 : U32}) ->
  {Nat.is_le(P.missing(old_mask,old),Nat.add(P.missing(new_mask,U32.or(old,added)),C.column_count(added))) == True{} : Bool}:
  match old_mask new_mask old added:
    case U32{+a} U32{+b} U32{o} U32{s}:
      gaps(32n,a,b,o,s,Equal.cong(U32,Word(32n),value => Subset.bits(value),U32.and(U32{a},U32.not(U32{b})),0,subset))

def head_union(+a: Bool, +b: Bool, +c: Bool, +d: Bool,
  ab: {Bool.and(a,Bool.not(b)) == False{} : Bool}, cd: {Bool.and(c,Bool.not(d)) == False{} : Bool}) ->
  {Bool.and(Bool.or(a,c),Bool.not(Bool.or(b,d))) == False{} : Bool}:
  match a b c d:
    case False{} False{} False{} False{}: {==}
    case False{} False{} False{} True{}: {==}
    case False{} False{} True{} False{}: Empty.absurd({True{} == False{} : Bool},A.false_true(Equal.sym(Bool,True{},False{},cd)))
    case False{} False{} True{} True{}: {==}
    case False{} True{} False{} False{}: {==}
    case False{} True{} False{} True{}: {==}
    case False{} True{} True{} False{}: {==}
    case False{} True{} True{} True{}: {==}
    case True{} False{} False{} False{}: Empty.absurd({True{} == False{} : Bool},A.false_true(Equal.sym(Bool,True{},False{},ab)))
    case True{} False{} False{} True{}: {==}
    case True{} False{} True{} False{}: Empty.absurd({True{} == False{} : Bool},A.false_true(Equal.sym(Bool,True{},False{},ab)))
    case True{} False{} True{} True{}: {==}
    case True{} True{} False{} False{}: {==}
    case True{} True{} False{} True{}: {==}
    case True{} True{} True{} False{}: {==}
    case True{} True{} True{} True{}: {==}

def union_words(+n: Nat, +a: Word(n), +b: Word(n), +c: Word(n), +d: Word(n),
  +ab: Order.Included(n,a,b), +cd: Order.Included(n,c,d)) ->
  Order.Included(n,Word.or(n,a,c),Word.or(n,b,d)):
  match n:
    case 0n: {==}
    case 1n+p:
      match a b c d:
        case WCon{+ah,+at} WCon{+bh,+bt} WCon{+ch,+ct} WCon{+dh,+dt}:
          %Equal.sym(Bool,Bool.and(Bool.or(ah,ch),Bool.not(Bool.or(bh,dh))),False{},
            head_union(ah,bh,ch,dh,
              Equal.cong(Word(1n+p),Bool,value => C.bit(1n+p,value,0n),Word.and(1n+p,WCon{ah,at},Word.not(1n+p,WCon{bh,bt})),Word.zero(1n+p),ab),
              Equal.cong(Word(1n+p),Bool,value => C.bit(1n+p,value,0n),Word.and(1n+p,WCon{ch,ct},Word.not(1n+p,WCon{dh,dt})),Word.zero(1n+p),cd))) :
            {WCon{_,Word.and(p,Word.or(p,at,ct),Word.not(p,Word.or(p,bt,dt)))} == Word.zero(1n+p) : Word(1n+p)}
          Equal.cong(Word(p),Word(1n+p),value => WCon{False{},value},
            Word.and(p,Word.or(p,at,ct),Word.not(p,Word.or(p,bt,dt))),Word.zero(p),
            union_words(p,at,bt,ct,dt,
              Equal.cong(Word(1n+p),Word(p),value => Subset.tail(p,value),Word.and(1n+p,WCon{ah,at},Word.not(1n+p,WCon{bh,bt})),Word.zero(1n+p),ab),
              Equal.cong(Word(1n+p),Word(p),value => Subset.tail(p,value),Word.and(1n+p,WCon{ch,ct},Word.not(1n+p,WCon{dh,dt})),Word.zero(1n+p),cd)))

def union_columns(+a: U32, +b: U32, +c: U32, +d: U32,
  ab: {U32.and(a,U32.not(b)) == 0 : U32}, cd: {U32.and(c,U32.not(d)) == 0 : U32}) ->
  {U32.and(U32.or(a,c),U32.not(U32.or(b,d))) == 0 : U32}:
  match a b c d:
    case U32{+aw} U32{+bw} U32{+cw} U32{+dw}:
      Equal.cong(Word(32n),U32,value => U32{value},
        Word.and(32n,Word.or(32n,aw,cw),Word.not(32n,Word.or(32n,bw,dw))),Word.zero(32n),
        union_words(32n,aw,bw,cw,dw,
          Equal.cong(U32,Word(32n),value => Subset.bits(value),U32.and(U32{aw},U32.not(U32{bw})),0,ab),
          Equal.cong(U32,Word(32n),value => Subset.bits(value),U32.and(U32{cw},U32.not(U32{dw})),0,cd)))

type ColumnPair is Data:
  ColumnPair{before: U32, added: U32}

def before_columns(pairs: +List<ColumnPair>) -> +List<U32>:
  match pairs:
    case Nil{}: []
    case Con{ColumnPair{before,added},tail}: Con{before,before_columns(tail)}

def after_columns(pairs: +List<ColumnPair>) -> +List<U32>:
  match pairs:
    case Nil{}: []
    case Con{ColumnPair{before,added},tail}: Con{U32.or(before,added),after_columns(tail)}

def sprite_count(pairs: +List<ColumnPair>) -> Nat:
  match pairs:
    case Nil{}: 0n
    case Con{ColumnPair{before,added},tail}: Nat.add(C.column_count(added),sprite_count(tail))

def PairOrders(pairs: +List<ColumnPair>) -> Data:
  match pairs:
    case Nil{}: Unit
    case Con{ColumnPair{+before,+added},tail}:
      Sigma<&2,&2,Landing.ColumnOrder(before,added),_ => PairOrders(tail)>

def marked_pairs(+pairs: +List<ColumnPair>, orders: PairOrders(pairs)) ->
  {U32.and(P.marked(before_columns(pairs)),U32.not(P.marked(after_columns(pairs)))) == 0 : U32}:
  match pairs orders:
    case Nil{} Unit{}: {==}
    case Con{ColumnPair{+before,+added},+tail} Tuple{first,rest}:
      union_columns(P.overhang(before),P.overhang(U32.or(before,added)),
        P.marked(before_columns(tail)),P.marked(after_columns(tail)),first,marked_pairs(tail,rest))

def cost_pairs(+pairs: +List<ColumnPair>, +old_mask: U32, +new_mask: U32,
  +subset: {U32.and(old_mask,U32.not(new_mask)) == 0 : U32}) ->
  {Nat.is_le(P.cost(before_columns(pairs),old_mask),
    Nat.add(P.cost(after_columns(pairs),new_mask),sprite_count(pairs))) == True{} : Bool}:
  match pairs:
    case Nil{}: {==}
    case Con{ColumnPair{+before,+added},+tail}:
      join_bounds(P.missing(old_mask,before),P.missing(new_mask,U32.or(before,added)),C.column_count(added),
        P.cost(before_columns(tail),old_mask),P.cost(after_columns(tail),new_mask),sprite_count(tail),
        column_gaps(old_mask,new_mask,before,added,subset),cost_pairs(tail,old_mask,new_mask,subset))

def aggregate(+pairs: +List<ColumnPair>, orders: PairOrders(pairs)) ->
  {Nat.is_le(P.cost(before_columns(pairs),P.marked(before_columns(pairs))),
    Nat.add(P.cost(after_columns(pairs),P.marked(after_columns(pairs))),sprite_count(pairs))) == True{} : Bool}:
  cost_pairs(pairs,P.marked(before_columns(pairs)),P.marked(after_columns(pairs)),marked_pairs(pairs,orders))

def column_pairs(before: G.Board, added: G.Board) -> +List<ColumnPair>:
  G.Board{a,b,c,d,e,f,g,h,i,j} = before
  G.Board{p,q,r,s,t,u,v,w,x,y} = added
  [ColumnPair{a,p},ColumnPair{b,q},ColumnPair{c,r},ColumnPair{d,s},ColumnPair{e,t},
   ColumnPair{f,u},ColumnPair{g,v},ColumnPair{h,w},ColumnPair{i,x},ColumnPair{j,y}]

def pair_orders(+before: G.Board, +added: G.Board, orders: Landing.BoardOrder(before,added)) ->
  PairOrders(column_pairs(before,added)):
  match before added:
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y}:
      match orders:
        case (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9): (p0,(p1,(p2,(p3,(p4,(p5,(p6,(p7,(p8,(p9,Unit{}))))))))))

def board_cost(+before: G.Board, +added: G.Board, orders: Landing.BoardOrder(before,added)) ->
  {Nat.is_le(P.value(before),Nat.add(P.value(Placement.or_board(before,added)),C.total(added))) == True{} : Bool}:
  match before added:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} G.Board{+p,+q,+r,+s,+t,+u,+v,+w,+x,+y}:
      aggregate(column_pairs(G.Board{a,b,c,d,e,f,g,h,i,j},G.Board{p,q,r,s,t,u,v,w,x,y}),
        pair_orders(G.Board{a,b,c,d,e,f,g,h,i,j},G.Board{p,q,r,s,t,u,v,w,x,y},orders))
