import Base
import ../Tetris/CodecPacked.bend as Packed
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayAddress.bend as AddressProof
import ./CodecArrayAddressLaws.bend as Address
import ./CodecArrayOrder.bend as Order
import ./CodecConvolution.bend as Conv
import ./CodecFactorOrder.bend as Factor
import ./CodecSlotDepthLaws.bend as Laws

def padded_value(+width: Nat,+word: Word(width)) ->
  {Word.to_nat(1n+width,Word.shr.pad(width,word)) == Word.to_nat(width,word) : Nat}:
  match width word:
    case 0n WNil{}: {==}
    case 1n++k WCon{False{},+tail}:
      Equal.cong(Nat,Nat,Nat.double,Word.to_nat(1n+k,Word.shr.pad(k,tail)),Word.to_nat(k,tail),padded_value(k,tail))
    case 1n++k WCon{True{},+tail}:
      Equal.cong(Nat,Nat,v => 1n+Nat.double(v),Word.to_nat(1n+k,Word.shr.pad(k,tail)),Word.to_nat(k,tail),padded_value(k,tail))

def word_value(+bit: Bool,+tail: Word(31n)) ->
  {Word.to_nat(32n,WCon{bit,tail}) == AddressProof.with_bit(bit,Word.to_nat(31n,tail)) : Nat}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def shifted_limit(+raw: U32,+bits: Nat) ->
  {Nat.is_lt(U32.to_nat(raw),Bits.word_range(1n+bits)) == Nat.is_lt(U32.to_nat(U32.shr(raw)),Bits.word_range(bits)) : Bool}:
  match raw:
    case U32{WCon{+bit,+tail}}:
      +half = Word.to_nat(31n,tail)
      +padded = Word.to_nat(32n,Word.shr.pad(31n,tail))
      +limit = Bits.word_range(bits)
      +whole = AddressProof.with_bit(bit,half)
      Equal.trans(Bool,Nat.is_lt(Word.to_nat(32n,WCon{bit,tail}),Nat.double(limit)),Nat.is_lt(whole,Nat.double(limit)),Nat.is_lt(padded,limit),
        Equal.cong(Nat,Bool,n => Nat.is_lt(n,Nat.double(limit)),Word.to_nat(32n,WCon{bit,tail}),whole,word_value(bit,tail)),
        Equal.trans(Bool,Nat.is_lt(whole,Nat.double(limit)),Nat.is_lt(half,limit),Nat.is_lt(padded,limit),
          AddressProof.compare_low(bit,half,limit),
          Equal.cong(Nat,Bool,n => Nat.is_lt(n,limit),half,padded,
            Equal.sym(Nat,padded,half,padded_value(31n,tail)))))

def shift_limit(+count: Nat,+bits: Nat,+raw: U32) ->
  {Nat.is_lt(U32.to_nat(raw),Bits.word_range(Nat.add(count,bits))) ==
    Nat.is_lt(U32.to_nat(U32.shrn(raw,count)),Bits.word_range(bits)) : Bool}:
  match count:
    case 0n: {==}
    case 1n++k:
      +n = U32.to_nat(raw)
      +shifted = U32.shrn(raw,k)
      +left : Nat = 1n+Nat.add(k,bits)
      +middle = Nat.add(k,1n+bits)
      Equal.trans(Bool,Nat.is_lt(n,Bits.word_range(left)),Nat.is_lt(n,Bits.word_range(middle)),Nat.is_lt(U32.to_nat(U32.shr(shifted)),Bits.word_range(bits)),
        Equal.cong(Nat,Bool,d => Nat.is_lt(n,Bits.word_range(d)),left,middle,Equal.sym(Nat,middle,left,A.add_succ(k,bits))),
        Equal.trans(Bool,Nat.is_lt(n,Bits.word_range(middle)),Nat.is_lt(U32.to_nat(shifted),Bits.word_range(1n+bits)),
          Nat.is_lt(U32.to_nat(U32.shr(shifted)),Bits.word_range(bits)),shift_limit(k,1n+bits,raw),shifted_limit(shifted,bits)))

def nat_zero_is_low(n: Nat) -> {Nat.is_eq(n,0n) == Nat.is_lt(n,1n) : Bool}:
  match n:
    case 0n: {==}
    case 1n: {==}
    case 2n+k: {==}

def word_zero_is_low(+raw: U32) -> {U32.is_eq(raw,0) == Nat.is_lt(U32.to_nat(raw),1n) : Bool}:
  +n = U32.to_nat(raw)
  Equal.trans(Bool,U32.is_eq(raw,0),Nat.is_eq(n,0n),Nat.is_lt(n,1n),
    Equal.cong(Cmp,Bool,Cmp.is_eq,U32.cmp(raw,0),Nat.cmp(n,0n),Address.codec_array_u32_order_exact(raw,0)),
    nat_zero_is_low(n))

def below_shift(+count: Nat,+raw: U32) ->
  {Nat.is_lt(U32.to_nat(raw),Bits.word_range(count)) == U32.is_eq(U32.shrn(raw,count),0) : Bool}:
  +shifted = U32.shrn(raw,count)
  +n = U32.to_nat(raw)
  Equal.trans(Bool,Nat.is_lt(n,Bits.word_range(count)),Nat.is_lt(n,Bits.word_range(Nat.add(count,0n))),U32.is_eq(shifted,0),
    Equal.cong(Nat,Bool,d => Nat.is_lt(n,Bits.word_range(d)),count,Nat.add(count,0n),
      Equal.sym(Nat,Nat.add(count,0n),count,A.add_zero(count))),
    Equal.trans(Bool,Nat.is_lt(n,Bits.word_range(Nat.add(count,0n))),Nat.is_lt(U32.to_nat(shifted),1n),U32.is_eq(shifted,0),
      shift_limit(count,0n,raw),
      Equal.sym(Bool,U32.is_eq(shifted,0),Nat.is_lt(U32.to_nat(shifted),1n),word_zero_is_low(shifted))))

def cut_bit(+count: Nat, fits: {Nat.is_le(count,4n) == True{} : Bool}) ->
  {U32.to_nat(U32.shln(1,count)) == Bits.word_range(count) : Nat}:
  match count:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n+k: Empty.absurd({U32.to_nat(U32.shln(1,5n+k)) == Bits.word_range(5n+k) : Nat},A.false_true(fits))

def LogAt(+fuel: Nat,+raw: U32,+start: Nat) -> Data:
  Sigma<&2,&2,Nat,+log =>
    Sigma<&2,&2,{U32.log2.go(fuel,raw,start) == Nat.add(start,log) : Nat},_ =>
      Sigma<&2,&2,{Nat.is_lt(U32.to_nat(raw),Bits.word_range(1n+log)) == True{} : Bool},_ =>
        {Nat.is_le(1n+log,Bits.word_range(fuel)) == True{} : Bool}>>>

def shift_slice(+raw: U32,+half: Nat,
  room: {Nat.is_lt(U32.to_nat(raw),Bits.word_range(Nat.double(half))) == True{} : Bool}) ->
  {Nat.is_lt(U32.to_nat(U32.shrn(raw,half)),Bits.word_range(half)) == True{} : Bool}:
  +n = U32.to_nat(raw)
  +width = Nat.is_lt(n,Bits.word_range(Nat.double(half)))
  +sum = Nat.is_lt(n,Bits.word_range(Nat.add(half,half)))
  Equal.trans(Bool,Nat.is_lt(U32.to_nat(U32.shrn(raw,half)),Bits.word_range(half)),sum,True{},
    Equal.sym(Bool,sum,Nat.is_lt(U32.to_nat(U32.shrn(raw,half)),Bits.word_range(half)),shift_limit(half,half,raw)),
    Equal.trans(Bool,sum,width,True{},
      Equal.cong(Nat,Bool,k => Nat.is_lt(n,Bits.word_range(k)),Nat.add(half,half),Nat.double(half),Order.double_sum(half)),room))

def below_cut(+raw: U32,+half: Nat,same: {U32.is_eq(U32.shrn(raw,half),0) == True{} : Bool}) ->
  {Nat.is_lt(U32.to_nat(raw),Bits.word_range(half)) == True{} : Bool}:
  Equal.trans(Bool,Nat.is_lt(U32.to_nat(raw),Bits.word_range(half)),U32.is_eq(U32.shrn(raw,half),0),True{},below_shift(half,raw),same)

def delta(+raw: U32,+step: Nat) -> Nat:
  Nat.mul(step,U32.to_nat(Bool.to_u32(U32.is_ne(U32.shrn(raw,step),0))))

def delta_mode(+raw: U32,+step: Nat,zero: Bool,
  read: {U32.is_eq(U32.shrn(raw,step),0) == zero : Bool}) ->
  {delta(raw,step) == Bool.pick(Nat,zero,0n,step) : Nat}:
  match zero:
    case True{}:
      Equal.trans(Nat,delta(raw,step),Nat.mul(step,0n),0n,
        Equal.cong(Bool,Nat,b => Nat.mul(step,U32.to_nat(Bool.to_u32(Bool.not(b)))),U32.is_eq(U32.shrn(raw,step),0),True{},read),
        Conv.mul_zero(step))
    case False{}:
      Equal.trans(Nat,delta(raw,step),Nat.mul(step,1n),step,
        Equal.cong(Bool,Nat,b => Nat.mul(step,U32.to_nat(Bool.to_u32(Bool.not(b)))),U32.is_eq(U32.shrn(raw,step),0),False{},read),
        Factor.mul_one(step))

def advance(+k: Nat,+raw: U32,+start: Nat,+half: Nat,+take: Nat,
  half_ok: {U32.to_nat(U32.shln(1,k)) == half : Nat},
  take_ok: {delta(raw,half) == take : Nat}) ->
  {U32.log2.go(1n+k,raw,start) == U32.log2.go(k,U32.shrn(raw,take),Nat.add(start,take)) : Nat}:
  +actual = U32.to_nat(U32.shln(1,k))
  +observed = delta(raw,actual)
  Equal.cong(Nat,Nat,d => U32.log2.go(k,U32.shrn(raw,d),Nat.add(start,d)),observed,take,
    Equal.trans(Nat,observed,delta(raw,half),take,Equal.cong(Nat,Nat,n => delta(raw,n),actual,half,half_ok),take_ok))

def skipped_step(+k: Nat,+raw: U32,+start: Nat,
  read: {U32.is_eq(U32.shrn(raw,Bits.word_range(k)),0) == True{} : Bool},
  fits: {Nat.is_le(k,4n) == True{} : Bool}) ->
  {U32.log2.go(1n+k,raw,start) == U32.log2.go(k,raw,start) : Nat}:
  +half = Bits.word_range(k)
  Equal.trans(Nat,U32.log2.go(1n+k,raw,start),U32.log2.go(k,raw,Nat.add(start,0n)),U32.log2.go(k,raw,start),
    advance(k,raw,start,half,0n,cut_bit(k,fits),delta_mode(raw,half,True{},read)),
    Equal.cong(Nat,Nat,b => U32.log2.go(k,raw,b),Nat.add(start,0n),start,A.add_zero(start)))

def upper_room(+step: Nat,+width: Nat, fits: {Nat.is_le(width,step) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(step,width),Nat.double(step)) == True{} : Bool}:
  A.le_right(Nat.add(step,width),Nat.add(step,step),Nat.double(step),Order.double_sum(step),A.add_left(step,width,step,fits))

def use_high(+k: Nat,+raw: U32,+start: Nat,
  read: {U32.is_eq(U32.shrn(raw,Bits.word_range(k)),0) == False{} : Bool},
  fits: {Nat.is_le(k,4n) == True{} : Bool},
  next: LogAt(k,U32.shrn(raw,Bits.word_range(k)),Nat.add(start,Bits.word_range(k)))) ->
  LogAt(1n+k,raw,start):
  (+log,(value,(room,bound))) = next
  +half = Bits.word_range(k)
  +shifted = U32.shrn(raw,half)
  +base = Nat.add(start,half)
  +length = Nat.add(half,log)
  +n = U32.to_nat(raw)
  +size = Nat.add(half,1n+log)
  +within = Nat.is_lt(n,Bits.word_range(size))
  +target = Nat.is_lt(n,Bits.word_range(1n+length))
  (length,(
    Equal.trans(Nat,U32.log2.go(1n+k,raw,start),U32.log2.go(k,shifted,base),Nat.add(start,length),
      advance(k,raw,start,half,half,cut_bit(k,fits),delta_mode(raw,half,False{},read)),
      Equal.trans(Nat,U32.log2.go(k,shifted,base),Nat.add(base,log),Nat.add(start,length),value,A.add_assoc(start,half,log))),
    (Equal.trans(Bool,target,within,True{},
      Equal.cong(Nat,Bool,d => Nat.is_lt(n,Bits.word_range(d)),1n+length,size,Equal.sym(Nat,size,1n+length,A.add_succ(half,log))),
      Equal.trans(Bool,within,Nat.is_lt(U32.to_nat(shifted),Bits.word_range(1n+log)),True{},shift_limit(half,1n+log,raw),room)),
      A.le_left(size,1n+length,Nat.double(half),A.add_succ(half,log),upper_room(half,1n+log,bound)))))

def use_low(+k: Nat,+raw: U32,+start: Nat,
  read: {U32.is_eq(U32.shrn(raw,Bits.word_range(k)),0) == True{} : Bool},
  fits: {Nat.is_le(k,4n) == True{} : Bool},next: LogAt(k,raw,start)) -> LogAt(1n+k,raw,start):
  (+log,(value,(room,bound))) = next
  +half = Bits.word_range(k)
  +sum = Nat.add(half,half)
  +half_ok = A.le_left(Nat.add(half,0n),half,sum,A.add_zero(half),A.add_left(half,0n,half,A.zero_le(half)))
  (log,(Equal.trans(Nat,U32.log2.go(1n+k,raw,start),U32.log2.go(k,raw,start),Nat.add(start,log),
    skipped_step(k,raw,start,read,fits),value),
    (room,A.le_trans(1n+log,half,Nat.double(half),bound,A.le_right(half,sum,Nat.double(half),Order.double_sum(half),half_ok)))))

def split_log(+k: Nat,+raw: U32,+start: Nat,zero: Bool,
  +read: {U32.is_eq(U32.shrn(raw,Bits.word_range(k)),0) == zero : Bool},
  fits: {Nat.is_le(k,4n) == True{} : Bool},
  room: {Nat.is_lt(U32.to_nat(raw),Bits.word_range(Bits.word_range(1n+k))) == True{} : Bool},
  next: @+value: U32 -> @+base: Nat ->
    {Nat.is_lt(U32.to_nat(value),Bits.word_range(Bits.word_range(k))) == True{} : Bool} -> LogAt(k,value,base)) ->
  LogAt(1n+k,raw,start):
  match zero:
    case True{}: use_low(k,raw,start,read,fits,next(raw,start,below_cut(raw,Bits.word_range(k),read)))
    case False{}:
      +half = Bits.word_range(k)
      use_high(k,raw,start,read,fits,next(U32.shrn(raw,half),Nat.add(start,half),shift_slice(raw,half,room)))

def log_bounded(+fuel: Nat,+raw: U32,+start: Nat,
  +fits: {Nat.is_le(fuel,5n) == True{} : Bool},
  room: {Nat.is_lt(U32.to_nat(raw),Bits.word_range(Bits.word_range(fuel))) == True{} : Bool}) -> LogAt(fuel,raw,start):
  match fuel:
    case 0n:
      (0n,(Equal.sym(Nat,Nat.add(start,0n),start,A.add_zero(start)),(room,{==})))
    case 1n++k:
      split_log(k,raw,start,U32.is_eq(U32.shrn(raw,Bits.word_range(k)),0),{==},fits,room,
        +v => +b => bound => log_bounded(k,v,b,A.le_step(k,4n,fits),bound))

def finish_raw(+natural: Nat,+raw: U32,exact: {U32.to_nat(raw) == natural : Nat},
  skip: {U32.log2(raw) == U32.log2.go(4n,raw,0n) : Nat},
  bounded: LogAt(4n,raw,0n)) -> Laws.Allocates(1n+natural,1n+U32.log2(raw)):
  (+log,(value,(room,bound))) = bounded
  +v = U32.to_nat(raw)
  +known = U32.log2(raw)
  +log_eq = Equal.trans(Nat,known,U32.log2.go(4n,raw,0n),log,skip,value)
  +size = Bits.word_range(1n+known)
  +reference = Bits.word_range(1n+log)
  (A.le_left(1n+log,1n+known,16n,Equal.cong(Nat,Nat,n => 1n+n,log,known,Equal.sym(Nat,known,log,log_eq)),bound),
    A.le_left(1n+v,1n+natural,size,Equal.cong(Nat,Nat,n => 1n+n,v,natural,exact),
      A.le_right(1n+v,reference,size,Equal.cong(Nat,Nat,n => Bits.word_range(1n+n),log,known,Equal.sym(Nat,known,log,log_eq)),
        A.lt_succ_le(v,reference,room))))

def raw_fits(+natural: Nat,+raw: U32,
  +exact: {U32.to_nat(raw) == natural : Nat},
  fits: {Nat.is_le(1n+natural,Bits.word_range(16n)) == True{} : Bool}) -> Laws.Allocates(1n+natural,1n+U32.log2(raw)):
  +v = U32.to_nat(raw)
  +test = U32.is_eq(U32.shrn(raw,16n),0)
  +low = Nat.is_lt(v,Bits.word_range(16n))
  +within = AddressProof.successor_le_lt(v,Bits.word_range(16n),
    A.le_left(1n+natural,1n+v,Bits.word_range(16n),Equal.cong(Nat,Nat,n => 1n+n,natural,v,Equal.sym(Nat,v,natural,exact)),fits))
  +read = Equal.trans(Bool,test,low,True{},Equal.sym(Bool,low,test,below_shift(16n,raw)),within)
  +span = Bits.word_range(4n)
  +entry = Equal.trans(Bool,Nat.is_lt(v,Bits.word_range(span)),low,True{},
    Equal.cong(Nat,Bool,k => Nat.is_lt(v,Bits.word_range(k)),span,16n,{==}),within)
  finish_raw(natural,raw,exact,skipped_step(4n,raw,0n,read,{==}),log_bounded(4n,raw,0n,{==},entry))

def adjust(+slots: Nat,+depth: Nat,+actual: Nat,
  exact: {depth == actual : Nat},bounds: Laws.Allocates(slots,depth)) -> Laws.Allocates(slots,actual):
  %exact : Laws.Allocates(slots,_)
  bounds

def positive_capacity(+last: Nat,
  +fits: {Nat.is_le(1n+last,Bits.word_range(16n)) == True{} : Bool}) -> Laws.Allocates(1n+last,Packed.slot_depth(1n+last)):
  +raw = U32.from_nat(last)
  +array_depth = Packed.slot_depth(1n+last)
  +from_last : Nat = 1n+U32.log2(raw)
  +exponent_ok = AddressProof.range_monotone(16n,32n,{==})
  adjust(1n+last,from_last,array_depth,
    Equal.cong(Nat,Nat,n => 1n+U32.log2(U32.from_nat(n)),last,Nat.sub(last,0n),Equal.sym(Nat,Nat.sub(last,0n),last,A.sub_zero(last))),
    raw_fits(last,raw,Bits.u32_from_nat_exact(last,A.le_trans(1n+last,Bits.word_range(16n),Bits.word_range(32n),fits,exponent_ok)),fits))

def Laws.codec_slot_depth_bounded(slots,fits):
  match slots:
    case 0n: ({==},{==})
    case 1n+last: positive_capacity(last,fits)
