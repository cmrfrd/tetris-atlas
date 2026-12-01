import Base
import ../Tetris/CodecRoofRetry.bend as Retry
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecDigits.bend as Exact
import ./CodecDigitsLaws.bend as Values
import ./CodecQuery.bend as A
import ./Arithmetic.bend as NatProof
import ./CodecDigitAddition.bend as Add
import ./CodecDigitPower.bend as PowerProof
import ./CodecDigitPowerLaws.bend as PowerLaws
import ./CodecRoofCorrection.bend as CorrectionProof
import ./CodecRoofCorrectionLaws.bend as Correction
import ./CodecRoofRetryLaws.bend as Laws

def merge_exact(+quota: Nat,+total: Nat,+lo: Nat,+hi: Nat,left: Upper.Receipt,right: Upper.Receipt,
  partition: {total == Nat.add(lo,hi) : Nat},
  +enough: {Nat.is_le(1n,quota) == True{} : Bool},
  limit: {Nat.is_le(1n+total,Nat.pow(1n+quota,11n)) == True{} : Bool},
  zero: Correction.Sound(1n+quota,lo,left),one: Correction.Sound(1n+quota,hi,right)) ->
  Correction.Sound(1n+quota,total,Retry.join(1n+quota,left,right)):
  match left right:
    case Upper.Exact{+a} Upper.Exact{+b}:
      (equal_lo,valid_lo) = zero
      (equal_hi,valid_hi) = one
      +base : Nat = 1n+quota
      +u = Values.value(base,a)
      +v = Values.value(base,b)
      +sum = Digits.add_at(base,a,b)
      +exact = Equal.trans(Nat,Values.value(base,sum),Nat.add(u,v),total,
        Values.codec_digits_add_exact(quota,a,b),
        Equal.trans(Nat,Nat.add(u,v),Nat.add(lo,hi),total,A.sum_exact(u,v,lo,hi,equal_lo,equal_hi),
          Equal.sym(Nat,total,Nat.add(lo,hi),partition)))
      (exact,PowerLaws.codec_digits_fit_below_power(base,11n,12n,sum,enough,
        Add.add_valid(quota,11n,a,b,enough,valid_lo,valid_hi),
        Equal.trans(Bool,Nat.is_le(1n+Values.value(base,sum),Nat.pow(base,11n)),Nat.is_le(1n+total,Nat.pow(base,11n)),True{},
          Equal.cong(Nat,Bool,n => Nat.is_le(1n+n,Nat.pow(base,11n)),Values.value(base,sum),total,exact),limit)))
    case Upper.Exact{_} Upper.Deferred{}: Unit{}
    case Upper.Exact{_} Upper.Unsupported{}: Unit{}
    case Upper.Deferred{} Upper.Exact{_}: Unit{}
    case Upper.Deferred{} Upper.Deferred{}: Unit{}
    case Upper.Deferred{} Upper.Unsupported{}: Unit{}
    case Upper.Unsupported{} Upper.Exact{_}: Unit{}
    case Upper.Unsupported{} Upper.Deferred{}: Unit{}
    case Upper.Unsupported{} Upper.Unsupported{}: Unit{}

def split_exact(~count: Dense.Counter(),~expected: +List<Bool> -> Nat,
  +quota: Nat,depth: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+fuel: Nat,receipt: Upper.Receipt,
  +enough: {Nat.is_le(1n,quota) == True{} : Bool},
  ready: Laws.Ready(~count,~expected,1n+quota,depth,key,prefix,fuel,receipt)) ->
  Correction.Sound(1n+quota,expected(prefix),Retry.step(~count,1n+quota,depth,key,prefix,fuel,receipt)):
  match depth receipt:
    case 0n _: ready
    case 1n+k Upper.Exact{_}: ready
    case 1n+k Upper.Unsupported{}: ready
    case 1n++k Upper.Deferred{}:
      (partition,(limit,(left,right))) = ready
      +base : Nat = 1n+quota
      +lo = Laws.child(prefix,False{})
      +hi = Laws.child(prefix,True{})
      merge_exact(quota,expected(prefix),expected(lo),expected(hi),
        Retry.step(~count,base,k,key,lo,fuel,count(key,lo,fuel)),
        Retry.step(~count,base,k,key,hi,fuel,count(key,hi,fuel)),partition,enough,limit,
        split_exact(~count,~expected,quota,k,key,lo,fuel,count(key,lo,fuel),enough,left),
        split_exact(~count,~expected,quota,k,key,hi,fuel,count(key,hi,fuel),enough,right))

def Laws.codec_roof_retry_exact(count,expected,quota,depth,key,prefix,fuel,enough,ready):
  +remaining = Laws.depth_at(depth,key,prefix)
  split_exact(~count,~expected,quota,remaining,key,prefix,fuel,count(key,prefix,fuel),enough,ready)

def child_length(prefix: +List<Bool>,+bit: Bool) ->
  {List.length(&2,Bool,Laws.child(prefix,bit)) == 1n+List.length(&2,Bool,prefix) : Nat}:
  match prefix:
    case Nil{}: {==}
    case Con{_,+tail}:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,Bool,Laws.child(tail,bit)),1n+List.length(&2,Bool,tail),
        child_length(tail,bit))

def child_width(+width: Nat,+prefix: +List<Bool>,+left: Nat,+bit: Bool,at: Laws.AtWidth(width,prefix,1n+left)) ->
  Laws.AtWidth(width,Laws.child(prefix,bit),left):
  +size = List.length(&2,Bool,prefix)
  +next = List.length(&2,Bool,Laws.child(prefix,bit))
  Equal.trans(Nat,Nat.add(next,left),Nat.add(size,1n+left),width,
    Equal.trans(Nat,Nat.add(next,left),1n+Nat.add(size,left),Nat.add(size,1n+left),
      Equal.cong(Nat,Nat,n => Nat.add(n,left),next,1n+size,child_length(prefix,bit)),
      Equal.sym(Nat,Nat.add(size,1n+left),1n+Nat.add(size,left),NatProof.add_succ(size,left))),at)

def split_ready(~count: Dense.Counter(),~expected: +List<Bool> -> Nat,
  +base: Nat,+depth: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+fuel: Nat,
  part: {expected(prefix) == Nat.add(expected(Laws.child(prefix,False{})),expected(Laws.child(prefix,True{}))) : Nat} &
    {Nat.is_le(1n+expected(prefix),Nat.pow(base,11n)) == True{} : Bool},
  zero: Laws.Ready(~count,~expected,base,depth,key,Laws.child(prefix,False{}),fuel,count(key,Laws.child(prefix,False{}),fuel)),
  one: Laws.Ready(~count,~expected,base,depth,key,Laws.child(prefix,True{}),fuel,count(key,Laws.child(prefix,True{}),fuel))) ->
  Laws.Ready(~count,~expected,base,1n+depth,key,prefix,fuel,Upper.Deferred{}):
  (sums,limits) = part
  (sums,(limits,(zero,one)))

def ready_source(~count: Dense.Counter(),~expected: +List<Bool> -> Nat,
  ~base: Nat,~key: Catalog.Key,~fuel: Nat,
  ~source: Laws.Source(~count,~expected,base,key,fuel),~partition: Laws.Partition(~expected,base,Catalog.width(key)),
  depth: Nat,remaining: Nat,+prefix: +List<Bool>,receipt: Upper.Receipt,
  +at: Laws.AtWidth(Catalog.width(key),prefix,remaining),
  +bounded: {Nat.is_le(depth,remaining) == True{} : Bool},
  sound: Correction.Sound(base,expected(prefix),receipt)) ->
  Laws.Ready(~count,~expected,base,depth,key,prefix,fuel,receipt):
  match depth remaining receipt:
    case 0n _ _: sound
    case 1n+k 0n receipts: Empty.absurd(Laws.Ready(~count,~expected,base,1n+k,key,prefix,fuel,receipts),NatProof.false_true(bounded))
    case 1n+k 1n+ +left Upper.Exact{_}: sound
    case 1n+k 1n+ +left Upper.Unsupported{}: sound
    case 1n++k 1n+ +left Upper.Deferred{}:
      +lo = Laws.child(prefix,False{})
      +hi = Laws.child(prefix,True{})
      +zero_at = child_width(Catalog.width(key),prefix,left,False{},at)
      +one_at = child_width(Catalog.width(key),prefix,left,True{},at)
      split_ready(~count,~expected,base,k,key,prefix,fuel,partition(prefix,left,at),
        ready_source(~count,~expected,~base,~key,~fuel,~source,~partition,k,left,lo,count(key,lo,fuel),zero_at,bounded,source(lo,left,zero_at)),
        ready_source(~count,~expected,~base,~key,~fuel,~source,~partition,k,left,hi,count(key,hi,fuel),one_at,bounded,source(hi,left,one_at)))

def depth_fits(+depth: Nat,+width: Nat,+prefix: +List<Bool>,+remaining: Nat,at: Laws.AtWidth(width,prefix,remaining)) ->
  {Nat.is_le(Nat.min(depth,Nat.sub(width,List.length(&2,Bool,prefix))),remaining) == True{} : Bool}:
  +size = List.length(&2,Bool,prefix)
  +rest = Nat.sub(width,size)
  +sum = Nat.add(size,remaining)
  +match_size = Equal.trans(Nat,rest,Nat.sub(sum,size),remaining,
    Equal.cong(Nat,Nat,v => Nat.sub(v,size),width,sum,Equal.sym(Nat,sum,width,at)),
    Equal.trans(Nat,Nat.sub(sum,size),Nat.sub(Nat.add(remaining,size),size),remaining,
      Equal.cong(Nat,Nat,v => Nat.sub(v,size),sum,Nat.add(remaining,size),NatProof.add_comm(size,remaining)),
      NatProof.subtract_added(remaining,size)))
  NatProof.le_right(Nat.min(depth,rest),rest,remaining,match_size,NatProof.min_le_r(depth,rest))

def Laws.codec_roof_retry_from_source(count,expected,quota,key,fuel,source,partition,depth,prefix,remaining,at,enough):
  +base : Nat = 1n+quota
  Laws.codec_roof_retry_exact(~count,~expected,quota,depth,key,prefix,fuel,enough,
    ready_source(~count,~expected,~base,~key,~fuel,~source,~partition,Laws.depth_at(depth,key,prefix),remaining,prefix,count(key,prefix,fuel),
      at,depth_fits(depth,Catalog.width(key),prefix,remaining,at),source(prefix,remaining,at)))
