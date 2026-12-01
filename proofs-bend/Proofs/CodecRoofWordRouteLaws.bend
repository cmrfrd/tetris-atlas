import Base
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofCorrectionLaws.bend as Receipt
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecRoofWordIntervalLaws.bend as Interval
import ./CodecWordPopulationLaws.bend as Words

# 286. The same prefix in the reference tree and native cursor

def grow(prefix: +List<Bool>,+route: Words.Route) -> Words.Route:
  match prefix:
    case Nil{}: route
    case Con{bit,tail}: grow(tail,Words.Branch{bit,route})

def select_child(+left: Nat,bit: Bool,table: Codec.Table<1n+left>) -> Codec.Table<left>:
  match bit table:
    case False{} Codec.Table{_,Codec.Fork{zero,_}}: zero
    case True{} Codec.Table{_,Codec.Fork{_,one}}: one

def subtree(route: Words.Route,+left: Nat,table: Codec.Table<Words.full_size(route,left)>) -> Codec.Table<left>:
  match route:
    case Words.Root{}: table
    case Words.Branch{bit,parent}: select_child(left,bit,subtree(parent,1n+left,table))

def state(route: Words.Route,+left: Nat,initial: Sweep.Cursor) -> Sweep.Cursor:
  match route:
    case Words.Root{}: initial
    case Words.Branch{bit,parent}: Sweep.step(left,state(parent,1n+left,initial),bit)

# Guarantees: the branch history of a chronological prefix reads back the original bits in that order.
# Why it matters: the physical counter consumes the same prefix as focus.
law codec_roof_route_forward:
  for +prefix: +List<Bool>
  {Interval.forward(grow(prefix,Words.Root{}),[]) == prefix : +List<Bool>}

# Guarantees: the route's completed width is its starting width plus the newly visited bits.
# Why it matters: focus can derive the route's exact width from its prefix-length guard.
law codec_roof_route_width:
  for +prefix: +List<Bool>
  for +route: Words.Route
  for +left: Nat
  {Words.full_size(grow(prefix,route),left) == Words.full_size(route,Nat.add(List.length(&2,Bool,prefix),left)) : Nat}

# Guarantees: appending one physical prefix bit adds exactly one branch to its selected route.
# Why it matters: the retry partition can reuse the ordinary child law without recomputing physical populations for both representations.
law codec_roof_route_appended_bit:
  for +prefix: +List<Bool>
  for +route: Words.Route
  for +bit: Bool
  {grow(List.append(&2,Bool,prefix,[bit]),route) == Words.Branch{bit,grow(prefix,route)} : Words.Route}

# Guarantees: building only the remaining decisions gives the same table as extracting the route from the original counted tree.
# Why it matters: the exact exclusion count belongs to the ordinary subtree used by rank and select.
law codec_roof_route_reference_subtree:
  for ~D: Data
  for ~rule: D -> +List<Bool> -> Bool
  for +route: Words.Route
  for +left: Nat
  for +data: D
  {subtree(route,left,Codec.build(~D,~rule,Words.full_size(route,left),data,[])) ==
    Codec.build(~D,~rule,left,data,Words.seen(route)) : Codec.Table<left>}

# Guarantees: the native restriction starts at the same board choices and visits the same bits as the reference route.
# Why it matters: the structural cursor and the exact count must refer to the same prefix.
law codec_roof_native_route_cursor:
  for +left: Nat
  for +route: Words.Route
  for +initial: Sweep.Cursor
  {Dense.restrict(Words.full_size(route,left),initial,Interval.forward(route,[])) ==
    state(route,left,initial) : Sweep.Cursor}

# Guarantees: a nonempty native query reverses its saved path into the exact physical prefix.
# Why it matters: a physical count receipt applies to the child on the actual native branch.
law codec_roof_native_route_query:
  for ~counter: Dense.Counter()
  for +key: Catalog.Key
  for +route: Words.Route
  for +fuel: Nat
  {Dense.query(~counter,key,Words.seen(route),fuel,False{}) ==
    counter(key,Interval.forward(route,[]),fuel) : Upper.Receipt}

# Guarantees: a native prefix query preserves exact canonical receipt evidence, including when structural zero skips the counter.
# Why it matters: the physical partition certifies a zero removal without evaluating a masked counter.
law codec_roof_native_route_receipt:
  for ~counter: Dense.Counter()
  for +base: Nat
  for +key: Catalog.Key
  for +route: Words.Route
  for +fuel: Nat
  for +structural: Digits.Number
  for +removed: Nat
  for +kept: Nat
  for partition: {Values.value(base,structural) == Nat.add(removed,kept) : Nat}
  for checked: (@_: {Digits.is_zero(structural) == False{} : Bool} ->
    Receipt.Sound(base,removed,counter(key,Interval.forward(route,[]),fuel)))
  Receipt.Sound(base,removed,Dense.query(~counter,key,Words.seen(route),fuel,Digits.is_zero(structural)))
