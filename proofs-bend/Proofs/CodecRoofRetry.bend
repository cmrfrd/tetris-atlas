import Base
import ../Tetris/CodecRoofRetry.bend as Retry
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecDigits.bend as Exact
import ./CodecDigitsLaws.bend as Values
import ./CodecQuery.bend as A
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
