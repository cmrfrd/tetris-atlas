# Count one strict upper-byte interval in a charged roof scan.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecRoofBound.bend as Bound
import ./CodecRoofCount.bend as Count
import ./CodecRoofMerge.bend as Merge
import ./CodecRoofUpper.bend as Upper

def accepts(limit: Nat,byte: Upper.Byte) -> Bool:
  Upper.Byte{bits,_,_} = byte
  Nat.is_lt(U32.to_nat(bits),limit)

def below(+limit: Nat,choices: +List<Upper.Byte>) -> +List<Upper.Byte>:
  match choices:
    case Nil{}: []
    case Con{+head,rest}: List.filter.put(Upper.Byte,head,below(limit,rest),accepts(limit,head))

def narrow(column: Nat,limit: Nat,options: +List<+List<Upper.Byte>>) -> +List<+List<Upper.Byte>>:
  match column options:
    case _ Nil{}: []
    case 0n Con{head,tail}: Con{below(limit,head),tail}
    case 1n+k Con{head,tail}: Con{head,narrow(k,limit,tail)}

type Query is Data:
  Query{base: Bound.RowQuery,column: Nat,limit: Nat}

def measure(+query: Query,picked: Bound.Restriction,depth: Nat) -> Upper.Receipt:
  Query{Bound.RowQuery{key,+fixed,cap,fuel},column,limit} = query
  Bound.Restriction{required,forbidden} = picked
  +options = narrow(column,limit,Bound.columns(fixed,required,forbidden))
  Bound.result(Bound.scan_with(~Merge.scan_charged,List.all(&2,+List<Upper.Byte>,Upper.nonempty,options),
    key,fixed,options,depth,cap,fuel))

def count_config(base: Nat,config: Maybe<&2,Nat>,prefix: +List<Bool>,column: Nat,limit: Nat,fuel: Nat) -> Upper.Receipt:
  match config:
    case None{}: Upper.Unsupported{}
    case Some{+cap}:
      +fixed = Upper.masks(10n,prefix)
      key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap}
      Bound.correct_rows(~Query,~measure,Query{Bound.RowQuery{key,fixed,cap,fuel},column,limit},
        base,7n,Bound.known_rows(fixed,0,0),0,0,0n)

def count(key: Catalog.Key,+prefix: +List<Bool>,+column: Nat,limit: Nat,fuel: Nat) -> Upper.Receipt:
  count_config(Digits.radix(),Bound.charged_config(key,
    Bool.and(Nat.is_le(List.length(&2,Bool,prefix),200n),Nat.is_lt(column,10n))),prefix,column,limit,fuel)
