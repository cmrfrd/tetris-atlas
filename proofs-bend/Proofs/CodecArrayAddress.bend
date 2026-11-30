import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/Cells.bend as Cells
import ./Collapse.bend as Collapse
import ./Scan.bend as Scan
import ./WordEquality.bend as W
import ./CodecArrayUpdate.bend as UpdateProof
import ./CodecArrayUpdateLaws.bend as Update
import ./CodecHistogramLaws.bend as Hist
import ./CodecArrayAddressLaws.bend as Laws
import ./CodecHistogram.bend as HistProof
import ./Bits.bend as Bits
import ./Arithmetic.bend as A
import ./Equality.bend as Logic

def all_from(~test: @parameter: Nat -> @+value: Nat -> Bool, +parameter: Nat, count: Nat, +start: Nat) -> Bool:
  match count:
    case 0n: True{}
    case 1n+k: Bool.and(test(parameter,start),all_from(~test,parameter,k,1n+start))

def checked_at(~test: @parameter: Nat -> @+value: Nat -> Bool,  +parameter: Nat, +index: Nat, +count: Nat, +start: Nat,
  within: {Nat.is_le(1n+index,count) == True{} : Bool}, proof: {all_from(~test,parameter,count,start) == True{} : Bool}) ->
  {test(parameter,Nat.add(index,start)) == True{} : Bool}:
  match index count:
    case _ 0n: Empty.absurd({test(parameter,Nat.add(index,start)) == True{} : Bool},A.false_true(within))
    case 0n 1n+k: Logic.and_left(test(parameter,start),all_from(~test,parameter,k,1n+start),proof)
    case 1n++i 1n+k:
      +next: Nat = 1n+start
      Equal.trans(Bool,test(parameter,1n+Nat.add(i,start)),test(parameter,Nat.add(i,next)),True{},
        Equal.cong(Nat,Bool,n => test(parameter,n),1n+Nat.add(i,start),Nat.add(i,next),
          Equal.sym(Nat,Nat.add(i,next),1n+Nat.add(i,start),A.add_succ(i,start))),
        checked_at(~test,parameter,i,k,next,within,Logic.and_right(test(parameter,start),all_from(~test,parameter,k,next),proof)))

def checked_from_zero(~test: @parameter: Nat -> @+value: Nat -> Bool, +parameter: Nat, +index: Nat, +count: Nat,
  within: {Nat.is_le(1n+index,count) == True{} : Bool}, proof: {all_from(~test,parameter,count,0n) == True{} : Bool}) ->
  {test(parameter,index) == True{} : Bool}:
  Equal.trans(Bool,test(parameter,index),test(parameter,Nat.add(index,0n)),True{},
    Equal.cong(Nat,Bool,n => test(parameter,n),index,Nat.add(index,0n),Equal.sym(Nat,Nat.add(index,0n),index,A.add_zero(index))),
    checked_at(~test,parameter,index,count,0n,within,proof))

def Laws.codec_histogram_small_allocation(slots,lower):
  checked_from_zero(~Laws.allocated,0n,slots,202n,lower,{==})

def append_cert(-T: Data,+depth: Nat,+value: T, +proof: {Laws.perfect(T,depth,Array.new(T,depth,value)) == True{} : Bool}) ->
  {Laws.perfect(T,1n+depth,Array.new(T,1n+depth,value)) == True{} : Bool}:
  +child = Laws.perfect(T,depth,Array.new(T,depth,value))
  Equal.trans(Bool,Bool.and(child,child),child,True{},
    Equal.cong(Bool,Bool,accepted => Bool.and(accepted,child),child,True{},proof),proof)

def Laws.codec_histogram_new_perfect(T,depth,value):
  match depth:
    case 0n: {==}
    case 1n++k: append_cert(T,k,value,Laws.codec_histogram_new_perfect(T,k,value))

def Laws.codec_histogram_new_width(T,depth,value):
  match depth:
    case 0n: {==}
    case 1n++k:
      Equal.cong(Array<T> & U32,Array<T> & U32,child => Array.size.node(T,Array.new(T,k,value),child),
        Array.size(T,Array.new(T,k,value)),(Array.new(T,k,value),Laws.width(k)),
        Laws.codec_histogram_new_width(T,k,value))

def low(bits: Nat, +n: Nat, word: Word(n)) -> Word(n):
  match bits n:
    case 0n _: Word.zero(n)
    case 1n+_ 0n: WNil{}
    case 1n+p 1n+k:
      match word:
        case WCon{head,tail}: WCon{head,low(p,k,tail)}

def power(n: Nat, depth: Nat) -> Word(n):
  match n depth:
    case 0n _: WNil{}
    case 1n+k 0n: WCon{True{},Word.zero(k)}
    case 1n+k 1n+p: WCon{False{},power(k,p)}

def mask_exact(+n: Nat, +depth: Nat, +word: Word(n)) ->
  {Word.and(n,word,Cells.low_mask(n,depth)) == low(depth,n,word) : Word(n)}:
  match n depth:
    case 0n 0n: {==}
    case 0n 1n+_: {==}
    case 1n+k 0n: Bits.and_zero_right(1n+k,word)
    case 1n++k 1n++d:
      match word:
        case WCon{False{},+tail}:
          W.cons(k,False{},Word.and(k,tail,Cells.low_mask(k,d)),low(d,k,tail),mask_exact(k,d,tail))
        case WCon{True{},+tail}:
          W.cons(k,True{},Word.and(k,tail,Cells.low_mask(k,d)),low(d,k,tail),mask_exact(k,d,tail))

def Split(+n: Nat, +depth: Nat, +word: Word(n)) -> Type:
  Either<&1,&1,
    {Cmp.is_lt(Word.cmp(n,low(1n+depth,n,word),power(n,depth))) == True{} : Bool} &
      {low(1n+depth,n,word) == low(depth,n,word) : Word(n)},
    {Cmp.is_lt(Word.cmp(n,low(1n+depth,n,word),power(n,depth))) == False{} : Bool} &
      {Word.sub(n,low(1n+depth,n,word),power(n,depth)) == low(depth,n,word) : Word(n)} &
      {Word.to_nat(n,low(1n+depth,n,word)) ==
        Nat.add(Bits.word_range(depth),Word.to_nat(n,low(depth,n,word))) : Nat}>

def empty_compare(+n: Nat) -> {Word.cmp(n,Word.zero(n),Word.zero(n)) == EQ{} : Cmp}:
  match n:
    case 0n: {==}
    case 1n++k:
      Equal.cong(Cmp,Cmp,t => Word.cmp.fin(False{},False{},t),Word.cmp(k,Word.zero(k),Word.zero(k)),EQ{},empty_compare(k))

def head_less(+n: Nat, +bit: Bool, compare: {Word.cmp(n,Word.zero(n),Word.zero(n)) == EQ{} : Cmp}) ->
  {Cmp.is_lt(Word.cmp(1n+n,WCon{bit,Word.zero(n)},WCon{True{},Word.zero(n)})) ==
    Bool.not(bit) : Bool}:
  match bit:
    case False{}:
      Equal.cong(Cmp,Bool,t => Cmp.is_lt(Word.cmp.fin(False{},True{},t)),Word.cmp(n,Word.zero(n),Word.zero(n)),EQ{},compare)
    case True{}:
      Equal.cong(Cmp,Bool,t => Cmp.is_lt(Word.cmp.fin(True{},True{},t)),Word.cmp(n,Word.zero(n),Word.zero(n)),EQ{},compare)

def first_split(+n: Nat, word: Word(1n+n)) -> Split(1n+n,0n,word):
  match word:
    case WCon{False{},_}: Inl{(head_less(n,False{},empty_compare(n)),{==})}
    case WCon{True{},_}:
      Inr{(head_less(n,True{},empty_compare(n)),
        W.cons(n,False{},Word.adc(n,Word.zero(n),Word.zero(n),True{},True{}),Word.zero(n),Scan.sub_zero(n,Word.zero(n))),
        {==})}

def less_with_zero(+head: Bool, tail: Cmp) ->
  {Cmp.is_lt(Word.cmp.fin(head,False{},tail)) == Cmp.is_lt(tail) : Bool}:
  match head tail:
    case False{} LT{}: {==}
    case False{} EQ{}: {==}
    case False{} GT{}: {==}
    case True{} LT{}: {==}
    case True{} EQ{}: {==}
    case True{} GT{}: {==}

def carry_less(+head: Bool, +tail: Cmp, +found: Bool, less: {Cmp.is_lt(tail) == found : Bool}) ->
  {Cmp.is_lt(Word.cmp.fin(head,False{},tail)) == found : Bool}:
  Equal.trans(Bool,Cmp.is_lt(Word.cmp.fin(head,False{},tail)),Cmp.is_lt(tail),found,less_with_zero(head,tail),less)

def double_add(+a: Nat, +b: Nat) ->
  {Nat.double(Nat.add(a,b)) == Nat.add(Nat.double(a),Nat.double(b)) : Nat}:
  match a:
    case 0n: {==}
    case 1n++k:
      Equal.cong(Nat,Nat,x => 2n+x,Nat.double(Nat.add(k,b)),Nat.add(Nat.double(k),Nat.double(b)),double_add(k,b))

def extended_value(+n: Nat, +depth: Nat, +bit: Bool, +wide: Word(n), +narrow: Word(n),
  charged: {Word.to_nat(n,wide) == Nat.add(Bits.word_range(depth),Word.to_nat(n,narrow)) : Nat}) ->
  {Word.to_nat(1n+n,WCon{bit,wide}) ==
    Nat.add(Bits.word_range(1n+depth),Word.to_nat(1n+n,WCon{bit,narrow})) : Nat}:
  match bit:
    case False{}:
      +width = Bits.word_range(depth)
      +count = Word.to_nat(n,narrow)
      Equal.trans(Nat,Nat.double(Word.to_nat(n,wide)),Nat.double(Nat.add(width,count)),Nat.add(Nat.double(width),Nat.double(count)),
        Equal.cong(Nat,Nat,Nat.double,Word.to_nat(n,wide),Nat.add(width,count),charged),double_add(width,count))
    case True{}:
      +width = Bits.word_range(depth)
      +count = Word.to_nat(n,narrow)
      +doubled = Nat.double(width)
      +small = Nat.double(count)
      Equal.trans(Nat,1n+Nat.double(Word.to_nat(n,wide)),1n+Nat.add(doubled,small),Nat.add(doubled,1n+small),
        Equal.cong(Nat,Nat,x => 1n+x,Nat.double(Word.to_nat(n,wide)),Nat.add(doubled,small),
          Equal.trans(Nat,Nat.double(Word.to_nat(n,wide)),Nat.double(Nat.add(width,count)),Nat.add(doubled,small),
            Equal.cong(Nat,Nat,Nat.double,Word.to_nat(n,wide),Nat.add(width,count),charged),double_add(width,count))),
        Equal.sym(Nat,Nat.add(doubled,1n+small),1n+Nat.add(doubled,small),A.add_succ(doubled,small)))

def carry_subtract(+n: Nat, +head: Bool, +wide: Word(n), +narrow: Word(n), +rhs: Word(n),
  tail: {Word.sub(n,wide,rhs) == narrow : Word(n)}) ->
  {Word.sub(1n+n,WCon{head,wide},WCon{False{},rhs}) == WCon{head,narrow} : Word(1n+n)}:
  match head:
    case False{}: W.cons(n,False{},Word.sub(n,wide,rhs),narrow,tail)
    case True{}: W.cons(n,True{},Word.sub(n,wide,rhs),narrow,tail)

def push_split(+n: Nat, +depth: Nat, +bit: Bool, +word: Word(n), split: Split(n,depth,word)) ->
  Split(1n+n,1n+depth,WCon{bit,word}):
  match split:
    case Inl{(less,same)}:
      +wide = low(1n+depth,n,word)
      +narrow = low(depth,n,word)
      +rhs = power(n,depth)
      Inl{(carry_less(bit,Word.cmp(n,wide,rhs),True{},less),W.cons(n,bit,wide,narrow,same))}
    case Inr{(more,subtract,value)}:
      +wide = low(1n+depth,n,word)
      +narrow = low(depth,n,word)
      +rhs = power(n,depth)
      Inr{(carry_less(bit,Word.cmp(n,wide,rhs),False{},more),
        carry_subtract(n,bit,wide,narrow,rhs,subtract),extended_value(n,depth,bit,wide,narrow,value))}

def split_power(+n: Nat, +depth: Nat, +word: Word(n), fits: {Nat.is_le(1n+depth,n) == True{} : Bool}) ->
  Split(n,depth,word):
  match n depth:
    case 0n _: Empty.absurd(Split(0n,depth,word),A.false_true(fits))
    case 1n+k 0n: first_split(k,word)
    case 1n++k 1n++d:
      match word:
        case WCon{bit,+tail}: push_split(k,d,bit,tail,split_power(k,d,tail,fits))

def shift_zero(+n: Nat) -> {Word.shl.put(n,False{},Word.zero(n)) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n++k:
      W.cons(k,False{},Word.shl.put(k,False{},Word.zero(k)),Word.zero(k),shift_zero(k))

def shift_zero_one(+n: Nat) ->
  {Word.shl.put(n,True{},Word.zero(n)) == power(n,0n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n++k:
      W.cons(k,True{},Word.shl.put(k,False{},Word.zero(k)),Word.zero(k),shift_zero(k))

def shift_power(+n: Nat, +depth: Nat) ->
  {Word.shl.put(n,False{},power(n,depth)) == power(n,1n+depth) : Word(n)}:
  match n depth:
    case 0n _: {==}
    case 1n++k 0n:
      W.cons(k,False{},Word.shl.put(k,True{},Word.zero(k)),power(k,0n),shift_zero_one(k))
    case 1n++k 1n++d:
      W.cons(k,False{},Word.shl.put(k,False{},power(k,d)),power(k,1n+d),shift_power(k,d))

def pad_zero(+n: Nat) -> {Word.shr.pad(n,Word.zero(n)) == Word.zero(1n+n) : Word(1n+n)}:
  match n:
    case 0n: {==}
    case 1n++k:
      W.cons(1n+k,False{},Word.shr.pad(k,Word.zero(k)),Word.zero(1n+k),pad_zero(k))

def pad_power(+n: Nat,+depth: Nat, fits: {Nat.is_le(1n+depth,n) == True{} : Bool}) ->
  {Word.shr.pad(n,power(n,depth)) == power(1n+n,depth) : Word(1n+n)}:
  match n depth:
    case 0n _: Empty.absurd({Word.shr.pad(0n,power(0n,depth)) == power(1n,depth) : Word(1n)},A.false_true(fits))
    case 1n++k 0n:
      W.cons(1n+k,True{},Word.shr.pad(k,Word.zero(k)),Word.zero(1n+k),pad_zero(k))
    case 1n++k 1n++d:
      W.cons(1n+k,False{},Word.shr.pad(k,power(k,d)),power(1n+k,d),pad_power(k,d,fits))

def with_bit(low: Bool, tail: Nat) -> Nat:
  match low:
    case False{}: Nat.double(tail)
    case True{}: 1n+Nat.double(tail)

def both_succeed(+a: Nat,+b: Nat,left: Bool,right: Bool,
  rest: {Nat.cmp(with_bit(left,a),with_bit(right,b)) == Word.cmp.fin(left,right,Nat.cmp(a,b)) : Cmp}) ->
  {Nat.cmp(with_bit(left,1n+a),with_bit(right,1n+b)) == Word.cmp.fin(left,right,Nat.cmp(1n+a,1n+b)) : Cmp}:
  match left right:
    case False{} False{}: rest
    case False{} True{}: rest
    case True{} False{}: rest
    case True{} True{}: rest

def cmp_bits(+a: Nat, +b: Nat, +left: Bool, +right: Bool) ->
  {Nat.cmp(with_bit(left,a),with_bit(right,b)) == Word.cmp.fin(left,right,Nat.cmp(a,b)) : Cmp}:
  match a b:
    case 0n 0n:
      match left right:
        case False{} False{}: {==}
        case False{} True{}: {==}
        case True{} False{}: {==}
        case True{} True{}: {==}
    case 0n 1n+k:
      match left right:
        case False{} False{}: {==}
        case False{} True{}: {==}
        case True{} False{}: {==}
        case True{} True{}: {==}
    case 1n+k 0n:
      match left right:
        case False{} False{}: {==}
        case False{} True{}: {==}
        case True{} False{}: {==}
        case True{} True{}: {==}
    case 1n+k 1n+j: both_succeed(k,j,left,right,cmp_bits(k,j,left,right))

def cmp_prefix(+n: Nat,+a: Word(n),+b: Word(n),+left: Bool,+right: Bool,
  proof: {Word.cmp(n,a,b) == Nat.cmp(Word.to_nat(n,a),Word.to_nat(n,b)) : Cmp}) ->
  {Word.cmp.fin(left,right,Word.cmp(n,a,b)) == Nat.cmp(with_bit(left,Word.to_nat(n,a)),with_bit(right,Word.to_nat(n,b))) : Cmp}:
  +al = Word.to_nat(n,a)
  +bl = Word.to_nat(n,b)
  +compare = Nat.cmp(al,bl)
  +concluded = Word.cmp.fin(left,right,compare)
  +expected = Nat.cmp(with_bit(left,al),with_bit(right,bl))
  Equal.trans(Cmp,Word.cmp.fin(left,right,Word.cmp(n,a,b)),concluded,expected,
    Equal.cong(Cmp,Cmp,outcome => Word.cmp.fin(left,right,outcome),Word.cmp(n,a,b),compare,proof),
    Equal.sym(Cmp,expected,concluded,cmp_bits(al,bl,left,right)))

def word_order(+width: Nat,+left: Word(width),+right: Word(width)) ->
  {Word.cmp(width,left,right) == Nat.cmp(Word.to_nat(width,left),Word.to_nat(width,right)) : Cmp}:
  match width:
    case 0n: {==}
    case 1n++n:
      match left right:
        case WCon{False{},+a} WCon{False{},+b}: cmp_prefix(n,a,b,False{},False{},word_order(n,a,b))
        case WCon{False{},+a} WCon{True{},+b}: cmp_prefix(n,a,b,False{},True{},word_order(n,a,b))
        case WCon{True{},+a} WCon{False{},+b}: cmp_prefix(n,a,b,True{},False{},word_order(n,a,b))
        case WCon{True{},+a} WCon{True{},+b}: cmp_prefix(n,a,b,True{},True{},word_order(n,a,b))

def Laws.codec_array_u32_order_exact(left,right):
  match left right:
    case U32{a} U32{b}: word_order(32n,a,b)

def compare_low(+bit: Bool,+tail: Nat,+size: Nat) ->
  {Nat.is_lt(with_bit(bit,tail),Nat.double(size)) == Nat.is_lt(tail,size) : Bool}:
  +a = Nat.cmp(with_bit(bit,tail),Nat.double(size))
  +b = Nat.cmp(tail,size)
  +top = Word.cmp.fin(bit,False{},b)
  Equal.trans(Bool,Cmp.is_lt(a),Cmp.is_lt(top),Cmp.is_lt(b),
    Equal.cong(Cmp,Bool,Cmp.is_lt,a,top,cmp_bits(tail,size,bit,False{})),less_with_zero(bit,b))

def smaller_word(+bit: Bool,+tail: Nat,+size: Nat,
  fits: {Nat.is_lt(with_bit(bit,tail),Nat.double(size)) == True{} : Bool}) ->
  {Nat.is_lt(tail,size) == True{} : Bool}:
  +full = Nat.is_lt(with_bit(bit,tail),Nat.double(size))
  +half = Nat.is_lt(tail,size)
  Equal.trans(Bool,half,full,True{},Equal.sym(Bool,full,half,compare_low(bit,tail,size)),fits)

def append_fits(+bit: Bool,+tail: Nat,+size: Nat, fits: {Nat.is_lt(tail,size) == True{} : Bool}) ->
  {Nat.is_lt(with_bit(bit,tail),Nat.double(size)) == True{} : Bool}:
  Equal.trans(Bool,Nat.is_lt(with_bit(bit,tail),Nat.double(size)),Nat.is_lt(tail,size),True{},compare_low(bit,tail,size),fits)

def half_lt_one(+value: Nat, double_small: {Nat.is_lt(Nat.double(value),1n) == True{} : Bool}) ->
  {Nat.is_lt(value,1n) == True{} : Bool}:
  match value:
    case 0n: {==}
    case 1n+k: Empty.absurd({Nat.is_lt(1n+k,1n) == True{} : Bool},A.false_true(double_small))

def zero_from_bound(+n: Nat,+word: Word(n), fits: {Nat.is_lt(Word.to_nat(n,word),1n) == True{} : Bool}) ->
  {Word.zero(n) == word : Word(n)}:
  match n:
    case 0n:
      match word:
        case WNil{}: {==}
    case 1n++k:
      match word:
        case WCon{False{},+tail}:
          W.cons(k,False{},Word.zero(k),tail,zero_from_bound(k,tail,half_lt_one(Word.to_nat(k,tail),fits)))
        case WCon{True{},+tail}:
          Empty.absurd({Word.zero(1n+k) == WCon{True{},tail} : Word(1n+k)},
            A.false_true(A.lt_succ_le(1n+Nat.double(Word.to_nat(k,tail)),1n,fits)))

def keeps_word(+depth: Nat,+n: Nat,+word: Word(n), fits: {Nat.is_lt(Word.to_nat(n,word),Bits.word_range(depth)) == True{} : Bool}) ->
  {low(depth,n,word) == word : Word(n)}:
  match depth n:
    case 0n _: zero_from_bound(n,word,fits)
    case 1n+d 0n:
      match word:
        case WNil{}: {==}
    case 1n++d 1n++k:
      match word:
        case WCon{False{},+tail}:
          W.cons(k,False{},low(d,k,tail),tail,
            keeps_word(d,k,tail,smaller_word(False{},Word.to_nat(k,tail),Bits.word_range(d),fits)))
        case WCon{True{},+tail}:
          W.cons(k,True{},low(d,k,tail),tail,
            keeps_word(d,k,tail,smaller_word(True{},Word.to_nat(k,tail),Bits.word_range(d),fits)))

def positive_width(+d: Nat) -> {Nat.is_lt(0n,Bits.word_range(d)) == True{} : Bool}:
  match d:
    case 0n: {==}
    case 1n++k: append_fits(False{},0n,Bits.word_range(k),positive_width(k))

def low_value_fits(+depth: Nat,+n: Nat,+word: Word(n)) ->
  {Nat.is_lt(Word.to_nat(n,low(depth,n,word)),Bits.word_range(depth)) == True{} : Bool}:
  match depth n:
    case 0n _:
      Equal.trans(Bool,Nat.is_lt(Word.to_nat(n,Word.zero(n)),1n),True{},True{},
        Equal.cong(Nat,Bool,x => Nat.is_lt(x,1n),Word.to_nat(n,Word.zero(n)),0n,Bits.zero_word_value(n)),{==})
    case 1n+d 0n: positive_width(1n+d)
    case 1n++d 1n++k:
      match word:
        case WCon{False{},+tail}:
          append_fits(False{},Word.to_nat(k,low(d,k,tail)),Bits.word_range(d),low_value_fits(d,k,tail))
        case WCon{True{},+tail}:
          append_fits(True{},Word.to_nat(k,low(d,k,tail)),Bits.word_range(d),low_value_fits(d,k,tail))

def shl_put(+n: Nat, +word: Word(n)) ->
  {Word.shl(n,word) == Word.shl.put(n,False{},word) : Word(n)}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{_,_}: {==}

def width_power(+depth: Nat) -> {Laws.width(depth) == U32{power(32n,depth)} : U32}:
  match depth:
    case 0n: {==}
    case 1n++d:
      +word = power(32n,d)
      Equal.trans(U32,U32.shl(Laws.width(d)),U32.shl(U32{word}),U32{power(32n,1n+d)},
        Equal.cong(U32,U32,U32.shl,Laws.width(d),U32{word},width_power(d)),
        W.u32(Word.shl(32n,word),power(32n,1n+d),
          Equal.trans(Word(32n),Word.shl(32n,word),Word.shl.put(32n,False{},word),power(32n,1n+d),
            shl_put(32n,word),shift_power(32n,d))))

def half_width(+d: Nat, fits: {Nat.is_le(1n+d,31n) == True{} : Bool}) ->
  {U32.shr(Laws.width(1n+d)) == Laws.width(d) : U32}:
  +upper : U32 = U32{power(32n,1n+d)}
  +lower : U32 = U32{power(32n,d)}
  Equal.trans(U32,U32.shr(Laws.width(1n+d)),U32.shr(upper),Laws.width(d),
    Equal.cong(U32,U32,U32.shr,Laws.width(1n+d),upper,width_power(1n+d)),
    Equal.trans(U32,U32.shr(upper),lower,Laws.width(d),
      W.u32(Word.shr(32n,power(32n,1n+d)),power(32n,d),pad_power(31n,d,fits)),
      Equal.sym(U32,Laws.width(d),lower,width_power(d))))

def select(+depth: Nat, +width: U32, +word: U32) -> Nat:
  Laws.chosen(depth,width,word,U32.is_lt(word,U32.shr(width)))

def child_transport(+depth: Nat, +size: U32, +big: U32, +little: U32,
  size_ok: {size == Laws.width(depth) : U32}, addr_ok: {big == little : U32}) ->
  {select(depth,size,big) == select(depth,Laws.width(depth),little) : Nat}:
  Equal.trans(Nat,select(depth,size,big),select(depth,Laws.width(depth),big),select(depth,Laws.width(depth),little),
    Equal.cong(U32,Nat,n => select(depth,n,big),size,Laws.width(depth),size_ok),
    Equal.cong(U32,Nat,x => select(depth,Laws.width(depth),x),big,little,addr_ok))

def cmp_native(+depth: Nat,+whole: Word(32n),+flag: Bool,
  half: {U32.shr(Laws.width(1n+depth)) == U32{power(32n,depth)} : U32},
  bit: {Cmp.is_lt(Word.cmp(32n,whole,power(32n,depth))) == flag : Bool}) ->
  {U32.is_lt(U32{whole},U32.shr(Laws.width(1n+depth))) == flag : Bool}:
  +wide : U32 = U32{whole}
  +mid = U32.shr(Laws.width(1n+depth))
  +rhs : U32 = U32{power(32n,depth)}
  Equal.trans(Bool,U32.is_lt(wide,mid),U32.is_lt(wide,rhs),flag,
    Equal.cong(U32,Bool,x => U32.is_lt(wide,x),mid,rhs,half),bit)

def take_left(+depth: Nat,+wide: Word(32n),+little: Word(32n),
  size: {U32.shr(Laws.width(1n+depth)) == Laws.width(depth) : U32},
  compare: {U32.is_lt(U32{wide},U32.shr(Laws.width(1n+depth))) == True{} : Bool},
  +address: {wide == little : Word(32n)},
  descend: {select(depth,Laws.width(depth),U32{little}) == Word.to_nat(32n,little) : Nat}) ->
  {select(1n+depth,Laws.width(1n+depth),U32{wide}) == Word.to_nat(32n,wide) : Nat}:
  +root = Laws.width(1n+depth)
  +mid = U32.shr(root)
  +lo : U32 = U32{little}
  +at : U32 = U32{wide}
  Equal.trans(Nat,select(1n+depth,root,at),select(depth,mid,at),Word.to_nat(32n,wide),
    Equal.cong(Bool,Nat,side => Laws.chosen(1n+depth,root,at,side),U32.is_lt(at,mid),True{},compare),
    Equal.trans(Nat,select(depth,mid,at),select(depth,Laws.width(depth),lo),Word.to_nat(32n,wide),
      child_transport(depth,mid,at,lo,size,W.u32(wide,little,address)),
      Equal.trans(Nat,select(depth,Laws.width(depth),lo),Word.to_nat(32n,little),Word.to_nat(32n,wide),descend,
        Equal.cong(Word(32n),Nat,w => Word.to_nat(32n,w),little,wide,Equal.sym(Word(32n),wide,little,address)))))

def take_right(+depth: Nat,+wide: Word(32n),+little: Word(32n),
  size: {U32.shr(Laws.width(1n+depth)) == Laws.width(depth) : U32},
  compare: {U32.is_lt(U32{wide},U32.shr(Laws.width(1n+depth))) == False{} : Bool},
  address: {U32.sub(U32{wide},U32.shr(Laws.width(1n+depth))) == U32{little} : U32},
  charged: {Word.to_nat(32n,wide) == Nat.add(Bits.word_range(depth),Word.to_nat(32n,little)) : Nat},
  descend: {select(depth,Laws.width(depth),U32{little}) == Word.to_nat(32n,little) : Nat}) ->
  {select(1n+depth,Laws.width(1n+depth),U32{wide}) == Word.to_nat(32n,wide) : Nat}:
  +root = Laws.width(1n+depth)
  +mid = U32.shr(root)
  +lo : U32 = U32{little}
  +at : U32 = U32{wide}
  +next = U32.sub(at,mid)
  +offset = Bits.word_range(depth)
  +partial = Nat.add(offset,select(depth,mid,next))
  +weight = Nat.add(offset,Word.to_nat(32n,little))
  Equal.trans(Nat,select(1n+depth,root,at),partial,Word.to_nat(32n,wide),
    Equal.cong(Bool,Nat,side => Laws.chosen(1n+depth,root,at,side),U32.is_lt(at,mid),False{},compare),
    Equal.trans(Nat,partial,weight,Word.to_nat(32n,wide),
      Equal.cong(Nat,Nat,mass => Nat.add(offset,mass),select(depth,mid,next),Word.to_nat(32n,little),
        Equal.trans(Nat,select(depth,mid,next),select(depth,Laws.width(depth),lo),Word.to_nat(32n,little),
          child_transport(depth,mid,next,lo,size,address),descend)),
      Equal.sym(Nat,Word.to_nat(32n,wide),weight,charged)))

def after_split(+depth: Nat,+word: Word(32n),
  +size: {U32.shr(Laws.width(1n+depth)) == Laws.width(depth) : U32},
  cut: Split(32n,depth,word),
  descend: {select(depth,Laws.width(depth),U32{low(depth,32n,word)}) == Word.to_nat(32n,low(depth,32n,word)) : Nat}) ->
  {select(1n+depth,Laws.width(1n+depth),U32{low(1n+depth,32n,word)}) == Word.to_nat(32n,low(1n+depth,32n,word)) : Nat}:
  match cut:
    case Inl{(left,address)}:
      +wide = low(1n+depth,32n,word)
      +narrow = low(depth,32n,word)
      +mid = U32.shr(Laws.width(1n+depth))
      power = Equal.trans(U32,mid,Laws.width(depth),U32{power(32n,depth)},size,width_power(depth))
      take_left(depth,wide,narrow,size,cmp_native(depth,wide,True{},power,left),address,descend)
    case Inr{(right,subtract,charged)}:
      +wide = low(1n+depth,32n,word)
      +narrow = low(depth,32n,word)
      +mid = U32.shr(Laws.width(1n+depth))
      +one = power(32n,depth)
      +power = Equal.trans(U32,mid,Laws.width(depth),U32{one},size,width_power(depth))
      +difference = Equal.trans(U32,U32.sub(U32{wide},mid),U32.sub(U32{wide},U32{one}),U32{narrow},
        Equal.cong(U32,U32,x => U32.sub(U32{wide},x),mid,U32{one},power),
        W.u32(Word.sub(32n,wide,one),narrow,subtract))
      take_right(depth,wide,narrow,size,cmp_native(depth,wide,False{},power,right),difference,charged,descend)

def select_masked(+depth: Nat,+word: Word(32n), +fits: {Nat.is_le(depth,31n) == True{} : Bool}) ->
  {select(depth,Laws.width(depth),U32{low(depth,32n,word)}) == Word.to_nat(32n,low(depth,32n,word)) : Nat}:
  match depth:
    case 0n: {==}
    case 1n++d:
      after_split(d,word,half_width(d,fits),split_power(32n,d,word,A.le_step(1n+d,31n,fits)),
        select_masked(d,word,A.le_trans(d,1n+d,31n,A.le_step(d,d,A.le_refl(d)),fits)))

def width_shifts(+depth: Nat) -> {Laws.width(depth) == U32.shln(1,depth) : U32}:
  match depth:
    case 0n: {==}
    case 1n++k:
      Equal.cong(U32,U32,U32.shl,Laws.width(k),U32.shln(1,k),width_shifts(k))

def masked_address(+depth: Nat, +word: Word(32n)) ->
  {Hist.address(Laws.width(depth),U32{word}) == U32{low(depth,32n,word)} : U32}:
  +width = Laws.width(depth)
  +mask = U32.sub(width,1)
  +low_bits = Cells.low_mask(32n,depth)
  +mask_ok = Equal.trans(U32,mask,U32.sub(U32.shln(1,depth),1),U32{low_bits},
    Equal.cong(U32,U32,w => U32.sub(w,1),width,U32.shln(1,depth),width_shifts(depth)),
    Collapse.mask_exact(depth))
  Equal.trans(U32,Hist.address(width,U32{word}),U32.and(U32{word},U32{low_bits}),U32{low(depth,32n,word)},
    Equal.cong(U32,U32,w => U32.and(U32{word},w),mask,U32{low_bits},mask_ok),
    W.u32(Word.and(32n,word,low_bits),low(depth,32n,word),mask_exact(32n,depth,word)))

def Laws.codec_array_masked_position_exact(depth,raw,fits):
  match raw:
    case U32{+word}:
      +width = Laws.width(depth)
      +mask = Hist.address(width,U32{word})
      +low = low(depth,32n,word)
      +view : U32 = U32{low}
      +cut = masked_address(depth,word)
      +count = Word.to_nat(32n,low)
      +number = U32.to_nat(mask)
      +absolute = Equal.cong(U32,Nat,U32.to_nat,view,mask,Equal.sym(U32,mask,view,cut))
      (Equal.trans(Nat,Laws.native_route(depth,U32{word}),select(depth,width,view),number,
        Equal.cong(U32,Nat,x => select(depth,width,x),mask,view,cut),
        Equal.trans(Nat,select(depth,width,view),count,number,select_masked(depth,word,fits),absolute)),
       Equal.trans(Bool,Nat.is_lt(number,Bits.word_range(depth)),Nat.is_lt(count,Bits.word_range(depth)),True{},
         Equal.cong(Nat,Bool,x => Nat.is_lt(x,Bits.word_range(depth)),number,count,Equal.sym(Nat,count,number,absolute)),
         low_value_fits(depth,32n,word)))

def Laws.codec_array_position_exact(depth,raw,fits,within):
  match raw:
    case U32{+word}:
      +width = Laws.width(depth)
      +mask = Hist.address(width,U32{word})
      +low = low(depth,32n,word)
      +view : U32 = U32{low}
      +route = select(depth,width,view)
      Equal.trans(Nat,Laws.native_route(depth,U32{word}),route,Word.to_nat(32n,word),
        Equal.cong(U32,Nat,x => select(depth,width,x),mask,view,masked_address(depth,word)),
        Equal.trans(Nat,route,Word.to_nat(32n,low),Word.to_nat(32n,word),select_masked(depth,word,fits),
          Equal.cong(Word(32n),Nat,w => Word.to_nat(32n,w),low,word,keeps_word(depth,32n,word,within))))

def new_depth(-T: Data, +depth: Nat, +value: T) -> Laws.AtDepth(T,depth,Array.new(T,depth,value)):
  match depth:
    case 0n: Unit{}
    case 1n+k: (new_depth(T,k,value),new_depth(T,k,value))

def width_from_depth(-T: Type,+depth: Nat,a: Array<T>,perfect: Laws.AtDepth(T,depth,a)) ->
  {Update.extent(T,a) == Laws.width(depth) : U32}:
  match depth a:
    case 0n ALeaf{_}: {==}
    case 0n ANode{left,right}:
      Empty.absurd({Update.extent(T,ANode{left,right}) == Laws.width(0n) : U32},perfect)
    case 1n+k ALeaf{value}:
      Empty.absurd({Update.extent(T,ALeaf{value}) == Laws.width(1n+k) : U32},perfect)
    case 1n++k ANode{left,_}:
      (lo,_) = perfect
      Equal.cong(U32,U32,U32.shl,Update.extent(T,left),Laws.width(k),width_from_depth(T,k,left,lo))

def same_leaf_gives_position(-T: Type, +depth: Nat, a: Array<T>, +width: U32, +x: U32, +y: U32, +left_x: Bool, +left_y: Bool, perfect: Laws.AtDepth(T,depth,a), same: {Update.same_leaf(T,a,width,x,y,left_x,left_y) == True{} : Bool}) ->
  {Laws.chosen(depth,width,x,left_x) == Laws.chosen(depth,width,y,left_y) : Nat}:
  match depth a left_x left_y:
    case 0n ALeaf{_} _ _: {==}
    case 0n ANode{_,_} _ _: Empty.absurd({0n == 0n : Nat},perfect)
    case 1n+k ALeaf{_} _ _:
      Empty.absurd({Laws.chosen(1n+k,width,x,left_x) == Laws.chosen(1n+k,width,y,left_y) : Nat},perfect)
    case 1n++k ANode{left,right} True{} True{}:
      (lo,_) = perfect
      +half = U32.shr(width)
      +quarter = U32.shr(half)
      same_leaf_gives_position(T,k,left,half,x,y,U32.is_lt(x,quarter),U32.is_lt(y,quarter),lo,same)
    case 1n++k ANode{left,right} False{} False{}:
      (_,hi) = perfect
      +half = U32.shr(width)
      +quarter = U32.shr(half)
      +after_x = U32.sub(x,half)
      +after_y = U32.sub(y,half)
      +side_x = U32.is_lt(after_x,quarter)
      +side_y = U32.is_lt(after_y,quarter)
      Equal.cong(Nat,Nat,n => Nat.add(Bits.word_range(k),n),
        Laws.chosen(k,half,after_x,side_x),Laws.chosen(k,half,after_y,side_y),
        same_leaf_gives_position(T,k,right,half,after_x,after_y,side_x,side_y,hi,same))
    case 1n+k ANode{_,_} True{} False{}:
      Empty.absurd({Laws.chosen(1n+k,width,x,True{}) == Laws.chosen(1n+k,width,y,False{}) : Nat},A.false_true(same))
    case 1n+k ANode{_,_} False{} True{}:
      Empty.absurd({Laws.chosen(1n+k,width,x,False{}) == Laws.chosen(1n+k,width,y,True{}) : Nat},A.false_true(same))

def Laws.codec_array_same_leaf_indices(T,depth,a,left,right,supported,left_fit,right_fit,perfect,same):
  +width = Laws.width(depth)
  +l = Laws.native_route(depth,left)
  +r = Laws.native_route(depth,right)
  +x = U32.to_nat(left)
  +y = U32.to_nat(right)
  Equal.trans(Nat,x,l,y,Equal.sym(Nat,l,x,Laws.codec_array_position_exact(depth,left,supported,left_fit)),
    Equal.trans(Nat,l,r,y,
      same_leaf_gives_position(T,depth,a,width,Hist.address(width,left),Hist.address(width,right),
        Hist.left_of(width,left),Hist.left_of(width,right),perfect,same),
      Laws.codec_array_position_exact(depth,right,supported,right_fit)))

def Laws.codec_array_allocate_depth(T,depth,value):
  new_depth(T,depth,value)

def Laws.codec_array_depth_width(T,depth,a,perfect):
  width_from_depth(T,depth,a,perfect)

def double_monotone(+a: Nat,+b: Nat, within: {Nat.is_le(a,b) == True{} : Bool}) ->
  {Nat.is_le(Nat.double(a),Nat.double(b)) == True{} : Bool}:
  match a b:
    case 0n _: A.zero_le(Nat.double(b))
    case 1n+k 0n: Empty.absurd({Nat.is_le(Nat.double(1n+k),0n) == True{} : Bool},A.false_true(within))
    case 1n+k 1n+j: double_monotone(k,j,within)

def range_monotone(+a: Nat,+b: Nat, within: {Nat.is_le(a,b) == True{} : Bool}) ->
  {Nat.is_le(Bits.word_range(a),Bits.word_range(b)) == True{} : Bool}:
  match a b:
    case 0n _: A.lt_succ_le(0n,Bits.word_range(b),positive_width(b))
    case 1n+k 0n:
      Empty.absurd({Nat.is_le(Bits.word_range(1n+k),Bits.word_range(0n)) == True{} : Bool},A.false_true(within))
    case 1n+k 1n+j:
      double_monotone(Bits.word_range(k),Bits.word_range(j),range_monotone(k,j,within))

def successor_le_lt(+a: Nat,+b: Nat, within: {Nat.is_le(1n+a,b) == True{} : Bool}) ->
  {Nat.is_lt(a,b) == True{} : Bool}:
  match a b:
    case 0n 0n: within
    case 0n 1n+k: {==}
    case 1n+k 0n: within
    case 1n+k 1n+j: successor_le_lt(k,j,within)

def Laws.codec_histogram_small_address(depth,slot,depth_ok,slot_ok):
  +range = Bits.word_range(depth)
  +width = Bits.word_range(32n)
  +at = U32.from_nat(slot)
  +native = U32.to_nat(at)
  +fits = A.le_trans(1n+slot,range,width,slot_ok,range_monotone(depth,32n,A.le_trans(depth,8n,32n,depth_ok,{==})))
  +numeric = Bits.u32_from_nat_exact(slot,fits)
  +index_ok = Equal.trans(Bool,Nat.is_lt(native,range),Nat.is_lt(slot,range),True{},
    Equal.cong(Nat,Bool,x => Nat.is_lt(x,range),native,slot,numeric),successor_le_lt(slot,range,slot_ok))
  Equal.trans(Nat,Laws.route(depth,slot),native,slot,
    Laws.codec_array_position_exact(depth,at,A.le_trans(depth,8n,31n,depth_ok,{==}),index_ok),numeric)

def model_keeps_depth(~T: Data, ~add: T -> T -> T, +depth: Nat, a: Array<T>, +width: U32, +index: U32, +value: T, +left: Bool,
  perfect: Laws.AtDepth(T,depth,a)) -> Laws.AtDepth(T,depth,Hist.edit_go(~T,~add,a,width,index,value,left)):
  match depth a left:
    case 0n ALeaf{_} _: Unit{}
    case 0n ANode{lo,hi} _:
      Empty.absurd(Laws.AtDepth(T,0n,Hist.edit_go(~T,~add,ANode{lo,hi},width,index,value,left)),perfect)
    case 1n+k ALeaf{old} _:
      Empty.absurd(Laws.AtDepth(T,1n+k,Hist.edit_go(~T,~add,ALeaf{old},width,index,value,left)),perfect)
    case 1n++k ANode{lo,hi} True{}:
      (left_ok,right_ok) = perfect
      +half = U32.shr(width)
      (model_keeps_depth(~T,~add,k,lo,half,index,value,U32.is_lt(index,U32.shr(half)),left_ok),right_ok)
    case 1n++k ANode{lo,hi} False{}:
      (left_ok,right_ok) = perfect
      +half = U32.shr(width)
      +next = U32.sub(index,half)
      (left_ok,model_keeps_depth(~T,~add,k,hi,half,next,value,U32.is_lt(next,U32.shr(half)),right_ok))

def transport_depth(-T: Type,+depth: Nat,-before: Array<T>,-after: Array<T>, same: {before == after : Array<T>},
  proof: Laws.AtDepth(T,depth,after)) -> Laws.AtDepth(T,depth,before):
  %Equal.sym(Array<T>,before,after,same) : Laws.AtDepth(T,depth,_)
  proof

def on_tree(~T: Data, ~add: T -> T -> T, +tree: UpdateProof.Tree<T>, +depth: Nat, +index: U32, +value: T, -after: Array<T>,
  found: {after == UpdateProof.updated(~T,~add,UpdateProof.build(T,tree),Update.extent(T,UpdateProof.build(T,tree)),index,value) : Array<T>},
  perfect: Laws.AtDepth(T,depth,UpdateProof.build(T,tree))) -> Laws.AtDepth(T,depth,after):
  +width = Update.extent(T,UpdateProof.build(T,tree))
  transport_depth(T,depth,after,UpdateProof.updated(~T,~add,UpdateProof.build(T,tree),width,index,value),found,
    model_keeps_depth(~T,~add,depth,UpdateProof.build(T,tree),width,Hist.address(width,index),value,Hist.left_of(width,index),perfect))

def saved_view(~T: Data,+depth: Nat,-before: Array<T>,+index: U32,+value: T,
  valid: Laws.AtDepth(T,depth,before), saved: UpdateProof.Snapshot(T,before)) ->
  Laws.AtDepth(T,depth,Array.set(T,before,index,value)):
  (+tree,+same) = saved
  %same : Laws.AtDepth(T,depth,Array.set(T,_,index,value))
  +width = Update.extent(T,UpdateProof.build(T,tree))
  on_tree(~T,~(_ => new => new),tree,depth,index,value,Array.set(T,UpdateProof.build(T,tree),index,value),
    UpdateProof.stored(~T,UpdateProof.build(T,tree),width,index,value,UpdateProof.size_matches(T,UpdateProof.build(T,tree)),
      Hist.codec_histogram_deposit_exact(~T,~(_ => new => new),index,value,UpdateProof.build(T,tree))),
    transport_depth(T,depth,UpdateProof.build(T,tree),before,same,valid))

def deposit_view(~T: Data,~add: T -> T -> T,+depth: Nat,-before: Array<T>,+index: U32,+value: T,
  valid: Laws.AtDepth(T,depth,before), saved: UpdateProof.Snapshot(T,before)) ->
  Laws.AtDepth(T,depth,Sweep.add_mass(~T,~add,index,value,before)):
  (+tree,+same) = saved
  %same : Laws.AtDepth(T,depth,Sweep.add_mass(~T,~add,index,value,_))
  +width = Update.extent(T,UpdateProof.build(T,tree))
  on_tree(~T,~add,tree,depth,index,value,Sweep.add_mass(~T,~add,index,value,UpdateProof.build(T,tree)),
    UpdateProof.deposited(~T,~add,UpdateProof.build(T,tree),width,index,value,UpdateProof.size_matches(T,UpdateProof.build(T,tree)),
      Hist.codec_histogram_deposit_exact(~T,~add,index,value,UpdateProof.build(T,tree))),
    transport_depth(T,depth,UpdateProof.build(T,tree),before,same,valid))

def Laws.codec_array_set_preserves_depth(T,depth,table,index,value,valid):
  saved_view(~T,depth,table,index,value,valid,UpdateProof.snapshot(T,table))

def Laws.codec_array_deposit_preserves_depth(T,add,depth,table,index,value,valid):
  deposit_view(~T,~add,depth,table,index,value,valid,UpdateProof.snapshot(T,table))
