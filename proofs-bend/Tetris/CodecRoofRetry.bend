# Retry a deferred roof count on disjoint next-bit partitions.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecRoofBound.bend as Bound
import ./CodecRoofDense.bend as Dense
import ./CodecRoofUpper.bend as Upper

def join(base: Nat,left: Upper.Receipt,right: Upper.Receipt) -> Upper.Receipt:
  match left right:
    case Upper.Exact{a} Upper.Exact{b}: Upper.Exact{Digits.add_at(base,a,b)}
    case Upper.Unsupported{} _: Upper.Unsupported{}
    case _ Upper.Unsupported{}: Upper.Unsupported{}
    case _ _: Upper.Deferred{}

def step(~count: Dense.Counter(),+base: Nat,depth: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+fuel: Nat,receipt: Upper.Receipt) -> Upper.Receipt:
  match depth receipt:
    case 1n++k Upper.Deferred{}:
      +lo = List.append(&2,Bool,prefix,[False{}])
      +hi = List.append(&2,Bool,prefix,[True{}])
      join(base,step(~count,base,k,key,lo,fuel,count(key,lo,fuel)),step(~count,base,k,key,hi,fuel,count(key,hi,fuel)))
    case _ _: receipt

def run_at(~count: Dense.Counter(),+base: Nat,depth: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+fuel: Nat) -> Upper.Receipt:
  step(~count,base,Nat.min(depth,Nat.sub(Catalog.width(key),List.length(&2,Bool,prefix))),key,prefix,fuel,count(key,prefix,fuel))

def exact(depth: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+fuel: Nat) -> Upper.Receipt:
  run_at(~Bound.exact,Digits.radix(),depth,key,prefix,fuel)
