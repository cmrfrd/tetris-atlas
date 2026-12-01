import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofPrefixLaws.bend as Prefix
import ./CodecRoofRecursiveCorrectionLaws.bend as Recursive
import ./CodecRoofUnionLaws.bend as Weight

# 255. Partition of weighted physical upper layouts

type Entry is Data:
  Entry{first: U32,rest: +List<U32>,weight: Nat}

def fits(layout: +List<U32>,+ones: U32,+zeros: U32) -> Bool:
  match layout:
    case Nil{}: True{}
    case Con{bits,tail}: Bool.and(Upper.matches(bits,ones,zeros),fits(tail,ones,zeros))

def uniform(layout: +List<U32>,+row: Nat,+filled: Bool) -> Bool:
  match layout:
    case Nil{}: True{}
    case Con{bits,tail}: Bool.and(Prefix.agrees(filled,Cells.cell(bits,row)),uniform(tail,row,filled))

def mixed_row(+layout: +List<U32>,+row: Nat) -> Bool:
  Bool.and(Bool.not(uniform(layout,row,False{})),Bool.not(uniform(layout,row,True{})))

def mixed(rows: Nat,+layout: +List<U32>) -> Bool:
  match rows:
    case 0n: True{}
    case 1n++k: Bool.and(mixed(k,layout),mixed_row(layout,k))

def contribution(+rows: Nat,+ones: U32,+zeros: U32,entry: Entry) -> Nat:
  Entry{first,rest,weight} = entry
  +layout : +List<U32> = Con{first,rest}
  Weight.charge(Bool.and(mixed(rows,layout),fits(layout,ones,zeros)),weight)

def count(+rows: Nat,+ones: U32,+zeros: U32,items: +List<Entry>) -> Nat:
  match items:
    case Nil{}: 0n
    case Con{head,tail}: Nat.add(contribution(rows,ones,zeros,head),count(rows,ones,zeros,tail))

def model(~D: Data,~items: @+context: D -> +List<Entry>,+context: D,+rows: Nat,+ones: U32,+zeros: U32) -> Nat:
  count(rows,ones,zeros,items(context))

# Guarantees: adding forced bits intersects the previous mask test with exactly the new test on every physical column.
# Why it matters: each subtraction child keeps all of its parent's constraints.
law codec_roof_layout_mask_intersection:
  for +layout: +List<U32>
  for +ones: U32
  for +zeros: U32
  for +more_ones: U32
  for +more_zeros: U32
  {fits(layout,U32.or(ones,more_ones),U32.or(zeros,more_zeros)) ==
    Bool.and(fits(layout,ones,zeros),fits(layout,more_ones,more_zeros)) : Bool}

# Guarantees: the actual row-correction mask updates partition a physical weighted population into disjoint mixed, empty and full classes.
# Why it matters: aggregate lower-board weights are counted once in the class of their physical upper layout.
law codec_roof_physical_row_partition:
  for ~D: Data
  for ~items: @+context: D -> +List<Entry>
  Recursive.Partition(~D,~model(~D,~items))
