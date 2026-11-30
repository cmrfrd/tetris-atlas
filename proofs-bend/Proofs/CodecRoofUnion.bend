import Base
import ../Tetris/CodecReachability.bend as Scan
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./Equality.bend as Eq
import ./CodecRoofUnionLaws.bend as Laws

def add_bounds(+a: Nat, +b: Nat, +c: Nat, +d: Nat,
  left: {Nat.is_le(a,c) == True{} : Bool}, right: {Nat.is_le(b,d) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(a,b),Nat.add(c,d)) == True{} : Bool}:
  A.le_trans(Nat.add(a,b),Nat.add(c,b),Nat.add(c,d),A.add_right(a,c,b,left),A.add_left(c,b,d,right))

def at_least(+weight: Nat, +more: Nat) -> {Nat.is_le(weight,Nat.add(weight,more)) == True{} : Bool}:
  A.le_left(Nat.add(weight,0n),weight,Nat.add(weight,more),A.add_zero(weight),A.add_left(weight,0n,more,A.zero_le(more)))

def charges(~D: Data, ~C: Data, ~bad: @+item: D -> @+test: C -> Bool, ~weight: @+item: D -> Nat,
  tests: +List<C>, +item: D) -> Nat:
  match tests:
    case Nil{}: 0n
    case Con{head,tail}: Nat.add(Laws.charge(bad(item,head),weight(item)),charges(~D,~C,~bad,~weight,tail,item))

def item_step(+fails: Bool, +later: Bool, +weight: Nat, +more: Nat,
  rest: Unit -> {Nat.is_le(weight,Nat.add(Laws.charge(Bool.not(later),weight),more)) == True{} : Bool}) ->
  {Nat.is_le(weight,Nat.add(Laws.charge(Bool.not(List.any.if(unit => later,fails)),weight),
    Nat.add(Laws.charge(fails,weight),more))) == True{} : Bool}:
  match fails:
    case False{}: rest(Unit{})
    case True{}: at_least(weight,more)

def item_bound(~D: Data, ~C: Data, ~bad: @+item: D -> @+test: C -> Bool, ~weight: @+item: D -> Nat,
  +tests: +List<C>, +item: D) ->
  {Nat.is_le(weight(item),Nat.add(Laws.charge(Bool.not(Scan.any(~C,~D,~bad,item,tests)),weight(item)),
    charges(~D,~C,~bad,~weight,tests,item))) == True{} : Bool}:
  match tests:
    case Nil{}: at_least(weight(item),0n)
    case Con{head,+tail}:
      item_step(bad(item,head),Scan.any(~C,~D,~bad,item,tail),weight(item),charges(~D,~C,~bad,~weight,tail,item),
        unit => item_bound(~D,~C,~bad,~weight,tail,item))

def transpose_cons(~D: Data, ~C: Data, ~bad: @+item: D -> @+test: C -> Bool, ~weight: @+item: D -> Nat,
  +tests: +List<C>, +item: D, +rest: +List<D>) ->
  {Laws.penalties(~D,~C,~bad,~weight,tests,Con{item,rest}) ==
    Nat.add(charges(~D,~C,~bad,~weight,tests,item),Laws.penalties(~D,~C,~bad,~weight,tests,rest)) : Nat}:
  match tests:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +a = Laws.charge(bad(item,head),weight(item))
      +b = Laws.loss(~D,~C,~bad,~weight,head,rest)
      +c = charges(~D,~C,~bad,~weight,tail,item)
      +d = Laws.penalties(~D,~C,~bad,~weight,tail,rest)
      +whole = Laws.penalties(~D,~C,~bad,~weight,tail,Con{item,rest})
      Equal.trans(Nat,Nat.add(Nat.add(a,b),whole),Nat.add(Nat.add(a,b),Nat.add(c,d)),Nat.add(Nat.add(a,c),Nat.add(b,d)),
        Equal.cong(Nat,Nat,n => Nat.add(Nat.add(a,b),n),whole,Nat.add(c,d),transpose_cons(~D,~C,~bad,~weight,tail,item,rest)),
        A.regroup(a,b,c,d))

def sum_bound(~D: Data, ~C: Data, ~bad: @+item: D -> @+test: C -> Bool, ~weight: @+item: D -> Nat,
  +tests: +List<C>, +items: +List<D>) ->
  {Nat.is_le(Laws.total(~D,~weight,items),
    Nat.add(Laws.kept(~D,~C,~bad,~weight,tests,items),Laws.penalties(~D,~C,~bad,~weight,tests,items))) == True{} : Bool}:
  match items:
    case Nil{}: A.zero_le(Laws.penalties(~D,~C,~bad,~weight,tests,[]))
    case Con{+head,+tail}:
      +a = Laws.charge(Bool.not(Scan.any(~C,~D,~bad,head,tests)),weight(head))
      +b = charges(~D,~C,~bad,~weight,tests,head)
      +c = Laws.kept(~D,~C,~bad,~weight,tests,tail)
      +d = Laws.penalties(~D,~C,~bad,~weight,tests,tail)
      +p = Laws.penalties(~D,~C,~bad,~weight,tests,items)
      +n = Laws.total(~D,~weight,items)
      A.le_right(n,Nat.add(Nat.add(a,b),Nat.add(c,d)),Nat.add(Nat.add(a,c),p),
        Equal.trans(Nat,Nat.add(Nat.add(a,b),Nat.add(c,d)),Nat.add(Nat.add(a,c),Nat.add(b,d)),Nat.add(Nat.add(a,c),p),
          A.regroup(a,b,c,d),
          Equal.cong(Nat,Nat,v => Nat.add(Nat.add(a,c),v),Nat.add(b,d),p,
            Equal.sym(Nat,p,Nat.add(b,d),transpose_cons(~D,~C,~bad,~weight,tests,head,tail)))),
        add_bounds(weight(head),Laws.total(~D,~weight,tail),Nat.add(a,b),Nat.add(c,d),
          item_bound(~D,~C,~bad,~weight,tests,head),sum_bound(~D,~C,~bad,~weight,tests,tail)))

def drop_bound(+penalty: Nat, +total: Nat, +kept: Nat, proof: {Nat.is_le(total,Nat.add(penalty,kept)) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(total,penalty),kept) == True{} : Bool}:
  match penalty total:
    case 0n _: A.le_left(total,Nat.sub(total,0n),kept,Equal.sym(Nat,Nat.sub(total,0n),total,A.sub_zero(total)),proof)
    case 1n+p 0n: A.zero_le(kept)
    case 1n+p 1n+n: drop_bound(p,n,kept,proof)

def Laws.codec_roof_union_lower_bound(D, C, bad, weight, tests, items):
  +total = Laws.total(~D,~weight,items)
  +loss = Laws.penalties(~D,~C,~bad,~weight,tests,items)
  +kept = Laws.kept(~D,~C,~bad,~weight,tests,items)
  drop_bound(loss,total,kept,A.le_right(total,Nat.add(kept,loss),Nat.add(loss,kept),A.add_comm(kept,loss),
    sum_bound(~D,~C,~bad,~weight,tests,items)))

def class_part(+r: Laws.RowClass, +value: Nat) ->
  {value == Nat.add(Laws.charge(Laws.same_class(r,Laws.Mixed{}),value),
    Nat.add(Laws.charge(Laws.same_class(r,Laws.Missing{}),value),Laws.charge(Laws.same_class(r,Laws.Filled{}),value))) : Nat}:
  match r:
    case Laws.Mixed{}: Equal.sym(Nat,Nat.add(value,0n),value,A.add_zero(value))
    case Laws.Missing{}: Equal.sym(Nat,Nat.add(value,0n),value,A.add_zero(value))
    case Laws.Filled{}: {==}

def regroup_three(+a: Nat, +b: Nat, +c: Nat, +x: Nat, +y: Nat, +z: Nat) ->
  {Nat.add(Nat.add(a,Nat.add(b,c)),Nat.add(x,Nat.add(y,z))) == Nat.add(Nat.add(a,x),Nat.add(Nat.add(b,y),Nat.add(c,z))) : Nat}:
  +start = Nat.add(Nat.add(a,Nat.add(b,c)),Nat.add(x,Nat.add(y,z)))
  +anchor = Nat.add(a,x)
  +middle = Nat.add(Nat.add(b,c),Nat.add(y,z))
  +end = Nat.add(Nat.add(b,y),Nat.add(c,z))
  Equal.trans(Nat,start,Nat.add(anchor,middle),Nat.add(anchor,end),
    A.regroup(a,Nat.add(b,c),x,Nat.add(y,z)),
    Equal.cong(Nat,Nat,v => Nat.add(anchor,v),middle,end,A.regroup(b,c,y,z)))

def row_partition(~D: Data, ~classify: @+item: D -> Laws.RowClass, ~weight: @+item: D -> Nat, +items: +List<D>) ->
  {Laws.total(~D,~weight,items) == Nat.add(Laws.class_mass(~D,~classify,~weight,Laws.Mixed{},items),
    Nat.add(Laws.class_mass(~D,~classify,~weight,Laws.Missing{},items),Laws.class_mass(~D,~classify,~weight,Laws.Filled{},items))) : Nat}:
  match items:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +v = weight(head)
      +r = classify(head)
      +a = Laws.charge(Laws.same_class(r,Laws.Mixed{}),v)
      +b = Laws.charge(Laws.same_class(r,Laws.Missing{}),v)
      +c = Laws.charge(Laws.same_class(r,Laws.Filled{}),v)
      +x = Laws.class_mass(~D,~classify,~weight,Laws.Mixed{},tail)
      +y = Laws.class_mass(~D,~classify,~weight,Laws.Missing{},tail)
      +z = Laws.class_mass(~D,~classify,~weight,Laws.Filled{},tail)
      +now = Nat.add(a,Nat.add(b,c))
      +rest = Laws.total(~D,~weight,tail)
      +separated = Nat.add(x,Nat.add(y,z))
      Equal.trans(Nat,Nat.add(v,rest),Nat.add(now,separated),Nat.add(Nat.add(a,x),Nat.add(Nat.add(b,y),Nat.add(c,z))),
        Equal.trans(Nat,Nat.add(v,rest),Nat.add(now,rest),Nat.add(now,separated),
          Equal.cong(Nat,Nat,k => Nat.add(k,rest),v,now,class_part(r,v)),
          Equal.cong(Nat,Nat,k => Nat.add(now,k),rest,separated,row_partition(~D,~classify,~weight,tail))),
        regroup_three(a,b,c,x,y,z))

def Laws.codec_roof_row_difference_exact(D, classify, weight, items):
  +kept = Laws.class_mass(~D,~classify,~weight,Laws.Mixed{},items)
  +lost = Nat.add(Laws.class_mass(~D,~classify,~weight,Laws.Missing{},items),
    Laws.class_mass(~D,~classify,~weight,Laws.Filled{},items))
  +whole = Laws.total(~D,~weight,items)
  Equal.trans(Nat,Nat.sub(whole,lost),Nat.sub(Nat.add(kept,lost),lost),kept,
    Equal.cong(Nat,Nat,n => Nat.sub(n,lost),whole,Nat.add(kept,lost),row_partition(~D,~classify,~weight,items)),
    A.subtract_added(kept,lost))

def solid_ceiling(+count: Nat) ->
  {Frontier.ceiling(List.replicate(Bool,count,True{}),Frontier.FirstRun{}) == False{} : Bool}:
  match count:
    case 0n: {==}
    case 1n+k: solid_ceiling(k)

def Laws.codec_roof_uniform_ceiling_closed(count, filled):
  match count filled:
    case 0n _: {==}
    case 1n+k False{}: Laws.codec_roof_uniform_ceiling_closed(k,False{})
    case 1n+k True{}: solid_ceiling(k)

def subtract_le(+high: Nat, +low: Nat, +whole: Nat, upper: {Nat.is_le(low,high) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(whole,high),Nat.sub(whole,low)) == True{} : Bool}:
  match high low whole:
    case _ _ 0n: {==}
    case _ 0n 1n+k:
      A.le_right(Nat.sub(1n+k,high),1n+k,Nat.sub(1n+k,0n),
        Equal.sym(Nat,Nat.sub(1n+k,0n),1n+k,A.sub_zero(1n+k)),A.sub_le(1n+k,high))
    case 0n 1n+r 1n+k:
      Empty.absurd({Nat.is_le(Nat.sub(1n+k,0n),Nat.sub(1n+k,1n+r)) == True{} : Bool},A.false_true(upper))
    case 1n+p 1n+r 1n+k: subtract_le(p,r,k,upper)

def Laws.codec_roof_retained_interval(structural, removed, low, high, lower, upper):
  (subtract_le(high,removed,structural,upper),subtract_le(removed,low,structural,lower))

def and_eq(+a: Bool, +b: Bool, +x: Bool, +y: Bool, p: {a == x : Bool}, q: {b == y : Bool}) ->
  {Bool.and(a,b) == Bool.and(x,y) : Bool}:
  Equal.trans(Bool,Bool.and(a,b),Bool.and(x,b),Bool.and(x,y),
    Equal.cong(Bool,Bool,t => Bool.and(t,b),a,x,p),Equal.cong(Bool,Bool,t => Bool.and(x,t),b,y,q))

def equal_heads(+a: Bool, +b: Bool, +p: Cmp, +q: Cmp, same: {Cmp.is_eq(p) == Cmp.is_eq(q) : Bool}) ->
  {Cmp.is_eq(Word.cmp.fin(a,a,p)) == Cmp.is_eq(Word.cmp.fin(b,b,q)) : Bool}:
  Equal.trans(Bool,Cmp.is_eq(Word.cmp.fin(a,a,p)),Cmp.is_eq(p),Cmp.is_eq(Word.cmp.fin(b,b,q)),
    Eq.cmp_equal_heads(a,p),Equal.trans(Bool,Cmp.is_eq(p),Cmp.is_eq(q),Cmp.is_eq(Word.cmp.fin(b,b,q)),
      same,Equal.sym(Bool,Cmp.is_eq(Word.cmp.fin(b,b,q)),Cmp.is_eq(q),Eq.cmp_equal_heads(b,q))))

def compare_head(+one: Bool, +required: Bool, +left: Cmp, +right: Cmp, same: {Cmp.is_eq(left) == Cmp.is_eq(right) : Bool}) ->
  {Cmp.is_eq(Word.cmp.fin(Bool.and(one,required),required,left)) ==
    Cmp.is_eq(Word.cmp.fin(Bool.and(Bool.not(one),required),False{},right)) : Bool}:
  match one required:
    case False{} False{}: equal_heads(False{},False{},left,right,same)
    case False{} True{}:
      Equal.trans(Bool,Cmp.is_eq(Word.cmp.fin(False{},True{},left)),False{},Cmp.is_eq(Word.cmp.fin(True{},False{},right)),
        Eq.cmp_different_heads(False{},left),
        Equal.sym(Bool,Cmp.is_eq(Word.cmp.fin(True{},False{},right)),False{},Eq.cmp_different_heads(True{},right)))
    case True{} False{}: equal_heads(False{},False{},left,right,same)
    case True{} True{}: equal_heads(True{},False{},left,right,same)

def require_equals_missing_zero(+n: Nat, +bits: Word(n), +want: Word(n)) ->
  {Cmp.is_eq(Word.cmp(n,Word.and(n,bits,want),want)) ==
    Cmp.is_eq(Word.cmp(n,Word.and(n,Word.not(n,bits),want),Word.zero(n))) : Bool}:
  match n bits want:
    case 0n _ _: {==}
    case 1n+k WCon{a,+rest} WCon{b,+tail}:
      compare_head(a,b,Word.cmp(k,Word.and(k,rest,tail),tail),
        Word.cmp(k,Word.and(k,Word.not(k,rest),tail),Word.zero(k)),require_equals_missing_zero(k,rest,tail))

def distribute_head(one: Bool, a: Bool, b: Bool) ->
  {Bool.and(one,Bool.or(a,b)) == Bool.or(Bool.and(one,a),Bool.and(one,b)) : Bool}:
  match one:
    case False{}: {==}
    case True{}: {==}

def distribute_mask(+n: Nat, +bits: Word(n), +a: Word(n), +b: Word(n)) ->
  {Word.and(n,bits,Word.or(n,a,b)) == Word.or(n,Word.and(n,bits,a),Word.and(n,bits,b)) : Word(n)}:
  match n bits a b:
    case 0n _ _ _: {==}
    case 1n+k WCon{+h,+t} WCon{+p,+r} WCon{+q,+s}:
      +head = Bool.and(h,Bool.or(p,q))
      +other = Bool.or(Bool.and(h,p),Bool.and(h,q))
      +left = Word.and(k,t,Word.or(k,r,s))
      +right = Word.or(k,Word.and(k,t,r),Word.and(k,t,s))
      Equal.trans(Word(1n+k),WCon{head,left},WCon{other,left},WCon{other,right},
        Equal.cong(Bool,Word(1n+k),flag => WCon{flag,left},head,other,distribute_head(h,p,q)),
        Equal.cong(Word(k),Word(1n+k),tail => WCon{other,tail},left,right,distribute_mask(k,t,r,s)))

def not_or(+a: Bool, +b: Bool) -> {Bool.not(Bool.or(Bool.not(a),Bool.not(b))) == Bool.and(a,b) : Bool}:
  match a b:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def double_not(+bit: Bool) -> {bit == Bool.not(Bool.not(bit)) : Bool}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def zero_union(+a: U32, +b: U32) -> {U32.is_zero(U32.or(a,b)) == Bool.and(U32.is_zero(a),U32.is_zero(b)) : Bool}:
  +whole = U32.or(a,b)
  +either = Bool.or(U32.is_ne(a,0),U32.is_ne(b,0))
  Equal.trans(Bool,U32.is_zero(whole),Bool.not(U32.is_ne(whole,0)),Bool.and(U32.is_zero(a),U32.is_zero(b)),
    double_not(U32.is_zero(whole)),Equal.trans(Bool,Bool.not(U32.is_ne(whole,0)),Bool.not(either),Bool.and(U32.is_zero(a),U32.is_zero(b)),
      Equal.cong(Bool,Bool,Bool.not,U32.is_ne(whole,0),either,Bits.u32_nonzero_or(a,b)),not_or(U32.is_zero(a),U32.is_zero(b))))

def both_forbidden(+bits: U32, +a: U32, +b: U32) ->
  {U32.is_zero(U32.and(bits,U32.or(a,b))) == Bool.and(U32.is_zero(U32.and(bits,a)),U32.is_zero(U32.and(bits,b))) : Bool}:
  match bits a b:
    case U32{+w} U32{+x} U32{+y}:
      +p = U32.and(U32{w},U32.or(U32{x},U32{y}))
      +q = U32.or(U32.and(U32{w},U32{x}),U32.and(U32{w},U32{y}))
      Equal.trans(Bool,U32.is_zero(p),U32.is_zero(q),
        Bool.and(U32.is_zero(U32.and(U32{w},U32{x})),U32.is_zero(U32.and(U32{w},U32{y}))),
        Equal.cong(U32,Bool,U32.is_zero,p,q,
          Equal.cong(Word(32n),U32,word => U32{word},Word.and(32n,w,Word.or(32n,x,y)),
            Word.or(32n,Word.and(32n,w,x),Word.and(32n,w,y)),distribute_mask(32n,w,x,y))),
        zero_union(U32.and(U32{w},U32{x}),U32.and(U32{w},U32{y})))

def require_zero(+bits: U32, +want: U32) -> {U32.is_eq(U32.and(bits,want),want) == U32.is_zero(U32.and(U32.not(bits),want)) : Bool}:
  match bits want:
    case U32{w} U32{q}: require_equals_missing_zero(32n,w,q)

def both_required(+bits: U32, +a: U32, +b: U32) ->
  {U32.is_eq(U32.and(bits,U32.or(a,b)),U32.or(a,b)) ==
    Bool.and(U32.is_eq(U32.and(bits,a),a),U32.is_eq(U32.and(bits,b),b)) : Bool}:
  +notbits = U32.not(bits)
  +left = U32.is_eq(U32.and(bits,a),a)
  +right = U32.is_eq(U32.and(bits,b),b)
  +x = U32.is_zero(U32.and(notbits,a))
  +y = U32.is_zero(U32.and(notbits,b))
  Equal.trans(Bool,U32.is_eq(U32.and(bits,U32.or(a,b)),U32.or(a,b)),U32.is_zero(U32.and(notbits,U32.or(a,b))),Bool.and(left,right),
    require_zero(bits,U32.or(a,b)),Equal.trans(Bool,U32.is_zero(U32.and(notbits,U32.or(a,b))),Bool.and(x,y),Bool.and(left,right),
      both_forbidden(notbits,a,b),and_eq(x,y,left,right,Equal.sym(Bool,left,x,require_zero(bits,a)),Equal.sym(Bool,right,y,require_zero(bits,b)))))

def exchange_checks(a: Bool, b: Bool, c: Bool, d: Bool) ->
  {Bool.and(Bool.and(a,b),Bool.and(c,d)) == Bool.and(Bool.and(a,c),Bool.and(b,d)) : Bool}:
  match a b c:
    case False{} _ _: {==}
    case True{} False{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} True{} _: {==}

def Laws.codec_roof_mask_intersection(bits, given, absent, required, forbidden):
  +r0 = U32.is_eq(U32.and(bits,given),given)
  +r1 = U32.is_eq(U32.and(bits,required),required)
  +s0 = U32.is_zero(U32.and(bits,absent))
  +s1 = U32.is_zero(U32.and(bits,forbidden))
  Equal.trans(Bool,Upper.matches(bits,U32.or(given,required),U32.or(absent,forbidden)),
    Bool.and(Bool.and(r0,r1),Bool.and(s0,s1)),Bool.and(Upper.matches(bits,given,absent),Upper.matches(bits,required,forbidden)),
    and_eq(U32.is_eq(U32.and(bits,U32.or(given,required)),U32.or(given,required)),U32.is_zero(U32.and(bits,U32.or(absent,forbidden))),
      Bool.and(r0,r1),Bool.and(s0,s1),both_required(bits,given,required),both_forbidden(bits,absent,forbidden)),
    exchange_checks(r0,r1,s0,s1))
