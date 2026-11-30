import Base
import ../Tetris/CodecReachability.bend as Scan
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier

# 104. Weighted union bound for the row exclusions

def charge(fails: Bool, weight: Nat) -> Nat:
  Bool.pick(Nat, fails, weight, 0n)

def total(~D: Data, ~weight: @+item: D -> Nat, items: +List<D>) -> Nat:
  match items:
    case Nil{}: 0n
    case Con{head,tail}: Nat.add(weight(head),total(~D,~weight,tail))

def kept(~D: Data, ~C: Data, ~bad: @+item: D -> @+test: C -> Bool, ~weight: @+item: D -> Nat,
  +tests: +List<C>, items: +List<D>) -> Nat:
  match items:
    case Nil{}: 0n
    case Con{+head,tail}:
      Nat.add(charge(Bool.not(Scan.any(~C,~D,~bad,head,tests)),weight(head)),kept(~D,~C,~bad,~weight,tests,tail))

def loss(~D: Data, ~C: Data, ~bad: @+item: D -> @+test: C -> Bool, ~weight: @+item: D -> Nat, +test: C, items: +List<D>) -> Nat:
  match items:
    case Nil{}: 0n
    case Con{+head,tail}: Nat.add(charge(bad(head,test),weight(head)),loss(~D,~C,~bad,~weight,test,tail))

def penalties(~D: Data, ~C: Data, ~bad: @+item: D -> @+test: C -> Bool, ~weight: @+item: D -> Nat,
  tests: +List<C>, +items: +List<D>) -> Nat:
  match tests:
    case Nil{}: 0n
    case Con{head,tail}: Nat.add(loss(~D,~C,~bad,~weight,head,items),penalties(~D,~C,~bad,~weight,tail,items))

# Guarantees: subtracting every individual failure count gives a lower bound on the mass passing all tests, even with overlapping failures.
# Why it matters: empty and full roof rows can be counted separately without storing the row summaries in the geometry table.
law codec_roof_union_lower_bound:
  for ~D: Data
  for ~C: Data
  for ~bad: @+item: D -> @+test: C -> Bool
  for ~weight: @+item: D -> Nat
  for +tests: +List<C>
  for +items: +List<D>
  {Nat.is_le(Nat.sub(total(~D,~weight,items),penalties(~D,~C,~bad,~weight,tests,items)),
    kept(~D,~C,~bad,~weight,tests,items)) == True{} : Bool}

type RowClass is Data:
  Mixed{}
  Missing{}
  Filled{}

def same_class(a: RowClass, b: RowClass) -> Bool:
  match a b:
    case Mixed{} Mixed{}: True{}
    case Missing{} Missing{}: True{}
    case Filled{} Filled{}: True{}
    case _ _: False{}

def class_mass(~D: Data, ~classify: @+item: D -> RowClass, ~weight: @+item: D -> Nat,
  class: RowClass, items: +List<D>) -> Nat:
  loss(~D,~RowClass,~(item => test => same_class(classify(item),test)),~weight,class,items)

# Guarantees: removing the empty and full classes of a single row leaves exactly the mass of its mixed class.
# Why it matters: applying the split inside the remaining row constraints corrects overlap exactly.
law codec_roof_row_difference_exact:
  for ~D: Data
  for ~classify: @+item: D -> RowClass
  for ~weight: @+item: D -> Nat
  for +items: +List<D>
  {Nat.sub(total(~D,~weight,items),
    Nat.add(class_mass(~D,~classify,~weight,Missing{},items),class_mass(~D,~classify,~weight,Filled{},items))) ==
    class_mass(~D,~classify,~weight,Mixed{},items) : Nat}

# Guarantees: a uniform ceiling never passes the separated-run test.
# Why it matters: exact row correction only needs to revisit the other seven upper rows.
law codec_roof_uniform_ceiling_closed:
  for +count: Nat
  for +filled: Bool
  {Frontier.ceiling(List.replicate(Bool,count,filled),Frontier.Leading{}) == False{} : Bool}

# Guarantees: subtracting the exclusion upper and lower bounds brackets the retained capacity.
law codec_roof_retained_interval:
  for +structural: Nat
  for +removed: Nat
  for +low: Nat
  for +high: Nat
  for lower: {Nat.is_le(low,removed) == True{} : Bool}
  for upper: {Nat.is_le(removed,high) == True{} : Bool}
  {Nat.is_le(Nat.sub(structural,high),Nat.sub(structural,removed)) == True{} : Bool} &
    {Nat.is_le(Nat.sub(structural,removed),Nat.sub(structural,low)) == True{} : Bool}

# Guarantees: combining fixed and uniform-row masks by bitwise union accepts exactly the intersection of their byte sets.
law codec_roof_mask_intersection:
  for +bits: U32
  for +given: U32
  for +absent: U32
  for +required: U32
  for +forbidden: U32
  {Upper.matches(bits,U32.or(given,required),U32.or(absent,forbidden)) ==
    Bool.and(Upper.matches(bits,given,absent),Upper.matches(bits,required,forbidden)) : Bool}
