import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofRetry.bend as Retry
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofCorrectionLaws.bend as Correction

# 289. Bounded fallback for deferred exclusion counts

def child(+prefix: +List<Bool>,bit: Bool) -> +List<Bool>:
  List.append(&2,Bool,prefix,[bit])

def depth_at(depth: Nat,+key: Catalog.Key,+prefix: +List<Bool>) -> Nat:
  Nat.min(depth,Nat.sub(Catalog.width(key),List.length(&2,Bool,prefix)))

def Ready(~count: Dense.Counter(),~expected: +List<Bool> -> Nat,
  +base: Nat,depth: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+fuel: Nat,receipt: Upper.Receipt) -> Type:
  match depth receipt:
    case 1n++k Upper.Deferred{}:
      +lo = child(prefix,False{})
      +hi = child(prefix,True{})
      {expected(prefix) == Nat.add(expected(lo),expected(hi)) : Nat} &
      ({Nat.is_le(1n+expected(prefix),Nat.pow(base,11n)) == True{} : Bool} &
       (Ready(~count,~expected,base,k,key,lo,fuel,count(key,lo,fuel)) &
        Ready(~count,~expected,base,k,key,hi,fuel,count(key,hi,fuel))))
    case _ _: Correction.Sound(base,expected(prefix),receipt)

# Guarantees: if the visited counter receipts and prefix partitions are exact, every exact fallback result is canonical and counts the requested prefix.
# Why it matters: retries may use smaller partitions without changing the codec's interval weights or accepting partial counts.
law codec_roof_retry_exact:
  for ~count: Dense.Counter()
  for ~expected: +List<Bool> -> Nat
  for +quota: Nat
  for +depth: Nat
  for +key: Catalog.Key
  for +prefix: +List<Bool>
  for +fuel: Nat
  for enough: {Nat.is_le(1n,quota) == True{} : Bool}
  for ready: Ready(~count,~expected,1n+quota,depth_at(depth,key,prefix),key,prefix,fuel,count(key,prefix,fuel))
  Correction.Sound(1n+quota,expected(prefix),Retry.run_at(~count,1n+quota,depth,key,prefix,fuel))

def AtWidth(+width: Nat,+prefix: +List<Bool>,+remaining: Nat) -> Data:
  {Nat.add(List.length(&2,Bool,prefix),remaining) == width : Nat}

def Source(~count: Dense.Counter(),~expected: +List<Bool> -> Nat,
  +base: Nat,+key: Catalog.Key,+fuel: Nat) -> Type:
  @+prefix: +List<Bool> -> @+remaining: Nat -> AtWidth(Catalog.width(key),prefix,remaining) ->
    Correction.Sound(base,expected(prefix),count(key,prefix,fuel))

def Partition(~expected: +List<Bool> -> Nat,+base: Nat,+width: Nat) -> Type:
  @+prefix: +List<Bool> -> @+left: Nat -> AtWidth(width,prefix,1n+left) ->
    {expected(prefix) == Nat.add(expected(child(prefix,False{})),expected(child(prefix,True{}))) : Nat} &
    {Nat.is_le(1n+expected(prefix),Nat.pow(base,11n)) == True{} : Bool}

# Guarantees: uniform prefix evidence covers the actual bounded retry, including its depth guard.
# Why it matters: callers prove local receipt and partition laws instead of constructing a retry tree.
law codec_roof_retry_from_source:
  for ~count: Dense.Counter()
  for ~expected: +List<Bool> -> Nat
  for ~quota: Nat
  for ~key: Catalog.Key
  for ~fuel: Nat
  for ~source: Source(~count,~expected,1n+quota,key,fuel)
  for ~partition: Partition(~expected,1n+quota,Catalog.width(key))
  for +depth: Nat
  for +prefix: +List<Bool>
  for +remaining: Nat
  for +at: AtWidth(Catalog.width(key),prefix,remaining)
  for enough: {Nat.is_le(1n,quota) == True{} : Bool}
  Correction.Sound(1n+quota,expected(prefix),Retry.run_at(~count,1n+quota,depth,key,prefix,fuel))
