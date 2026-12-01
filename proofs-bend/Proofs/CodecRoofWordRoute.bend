import Base
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofCorrection.bend as ReceiptProof
import ./CodecRoofCorrectionLaws.bend as Receipt
import ./CodecDigitSubtract.bend as Sub
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecDigits.bend as Digits
import ./Arithmetic.bend as A
import ./CodecRoofWordInterval.bend as IntervalProof
import ./CodecRoofWordIntervalLaws.bend as Interval
import ./CodecWordPopulationLaws.bend as Words
import ./CodecWordPopulation.bend as Counts

import ./CodecRoofWordRouteLaws.bend as Laws

def reverse_seen(route: Words.Route,+tail: +List<Bool>) ->
  {List.reverse.go(&2,Bool,Words.seen(route),tail) == Interval.forward(route,tail) : +List<Bool>}:
  match route:
    case Words.Root{}: {==}
    case Words.Branch{bit,parent}: reverse_seen(parent,Con{bit,tail})

def forward_grow(prefix: +List<Bool>,+route: Words.Route,+tail: +List<Bool>) ->
  {Interval.forward(Laws.grow(prefix,route),tail) == Interval.forward(route,List.append(&2,Bool,prefix,tail)) : +List<Bool>}:
  match prefix:
    case Nil{}: {==}
    case Con{bit,rest}: forward_grow(rest,Words.Branch{bit,route},tail)

def append_nil(bits: +List<Bool>) -> {List.append(&2,Bool,bits,[]) == bits : +List<Bool>}:
  match bits:
    case Nil{}: {==}
    case Con{+bit,+tail}:
      Equal.cong(+List<Bool>,+List<Bool>,rest => Con{bit,rest},List.append(&2,Bool,tail,[]),tail,append_nil(tail))

def Laws.codec_roof_route_forward(prefix):
  Equal.trans(+List<Bool>,Interval.forward(Laws.grow(prefix,Words.Root{}),[]),List.append(&2,Bool,prefix,[]),prefix,
    forward_grow(prefix,Words.Root{},[]),append_nil(prefix))

def Laws.codec_roof_route_width(prefix,route,left):
  match prefix:
    case Nil{}: {==}
    case Con{+bit,+tail}:
      +n = List.length(&2,Bool,tail)
      +branch : Words.Route = Words.Branch{bit,route}
      Equal.trans(Nat,Words.full_size(Laws.grow(tail,branch),left),Words.full_size(route,1n+Nat.add(n,left)),Words.full_size(route,Nat.add(1n+n,left)),
        Laws.codec_roof_route_width(tail,branch,left),{==})

def Laws.codec_roof_route_appended_bit(prefix,route,bit):
  match prefix:
    case Nil{}: {==}
    case Con{head,tail}: Laws.codec_roof_route_appended_bit(tail,Words.Branch{head,route},bit)

def built_child(~D: Data,~rule: D -> +List<Bool> -> Bool,+left: Nat,bit: Bool,+data: D,+seen: +List<Bool>) ->
  {Laws.select_child(left,bit,Codec.build(~D,~rule,1n+left,data,seen)) ==
    Codec.build(~D,~rule,left,data,Con{bit,seen}) : Codec.Table<left>}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def Laws.codec_roof_route_reference_subtree(D,rule,route,left,data):
  match route:
    case Words.Root{}: {==}
    case Words.Branch{+bit,+parent}:
      +full = Words.full_size(parent,1n+left)
      +from = Laws.subtree(parent,1n+left,Codec.build(~D,~rule,full,data,[]))
      +tree = Codec.build(~D,~rule,1n+left,data,Words.seen(parent))
      +want = Codec.build(~D,~rule,left,data,Con{bit,Words.seen(parent)})
      Equal.trans(Codec.Table<left>,Laws.select_child(left,bit,from),Laws.select_child(left,bit,tree),want,
        Equal.cong(Codec.Table<1n+left>,Codec.Table<left>,value => Laws.select_child(left,bit,value),from,tree,Laws.codec_roof_route_reference_subtree(~D,~rule,parent,1n+left,data)),
        built_child(~D,~rule,left,bit,data,Words.seen(parent)))

def restrict_extend(route: Words.Route,+left: Nat,+initial: Sweep.Cursor,+extra: +List<Bool>) ->
  {Dense.restrict(Words.full_size(route,left),initial,Interval.forward(route,extra)) ==
    Dense.restrict(left,Laws.state(route,left,initial),extra) : Sweep.Cursor}:
  match route:
    case Words.Root{}: {==}
    case Words.Branch{bit,parent}: restrict_extend(parent,1n+left,initial,Con{bit,extra})

def restrict_empty(n: Nat,+cursor: Sweep.Cursor) ->
  {Dense.restrict(n,cursor,[]) == cursor : Sweep.Cursor}:
  match n:
    case 0n: {==}
    case 1n+k: {==}

def Laws.codec_roof_native_route_cursor(left,route,initial):
  +there = Laws.state(route,left,initial)
  Equal.trans(Sweep.Cursor,Dense.restrict(Words.full_size(route,left),initial,Interval.forward(route,[])),
    Dense.restrict(left,there,[]),there,restrict_extend(route,left,initial,[]),restrict_empty(left,there))

def Laws.codec_roof_native_route_query(counter,key,route,fuel):
  Equal.cong(+List<Bool>,Upper.Receipt,bits => counter(key,bits,fuel),
    List.reverse(&2,Bool,Words.seen(route)),Interval.forward(route,[]),reverse_seen(route,[]))

def zero_removed(removed: Nat,+kept: Nat,partition: {0n == Nat.add(removed,kept) : Nat}) ->
  {0n == removed : Nat}:
  match removed:
    case 0n: {==}
    case 1n+k:
      Empty.absurd({0n == 1n+k : Nat},
        A.false_true(Equal.cong(Nat,Bool,n => Nat.is_lt(0n,n),0n,1n+Nat.add(k,kept),partition)))

def Laws.codec_roof_native_route_receipt(counter,base,key,route,fuel,structural,removed,kept,partition,checked):
  match structural:
    case Digits.NumberZero{}: (zero_removed(removed,kept,partition),Sub.zero_valid(base,11n))
    case Digits.NumberDigit{_,_}:
      %Equal.sym(Upper.Receipt,Dense.query(~counter,key,Words.seen(route),fuel,False{}),
        counter(key,Interval.forward(route,[]),fuel),Laws.codec_roof_native_route_query(~counter,key,route,fuel)) :
        Receipt.Sound(base,removed,_)
      checked({==})
