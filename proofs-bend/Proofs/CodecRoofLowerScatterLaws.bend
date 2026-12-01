import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecArrayAddressLaws.bend as Address
import ./CodecHistogramMaskedLaws.bend as Mask

# 186. Weighted row deposits in the lower roof coefficient table

def measure(~mass: Digits.Number -> Nat,entry: Array<Digits.Number> & Digits.Number) -> Nat:
  (_,amount) = entry
  mass(amount)

def read(~mass: Digits.Number -> Nat,+at: U32,table: Array<Digits.Number>) -> Nat:
  measure(~mass,Array.get(Digits.Number,table,at))

def Ready(~mass: Digits.Number -> Nat,+depth: Nat,+at: U32,-expected: Nat,table: Array<Digits.Number>) -> Data:
  Sigma<&2,&2,Address.AtDepth(Digits.Number,depth,table),_ => {read(~mass,at,table) == expected : Nat}>

def Additive(~mass: Digits.Number -> Nat,~add: Digits.Number -> Digits.Number -> Digits.Number) -> Type:
  @+left: Digits.Number -> @+right: Digits.Number ->
    {mass(add(left,right)) == Nat.add(mass(left),mass(right)) : Nat}

def Scaled(~mass: Digits.Number -> Nat,~scale: Nat -> Digits.Number -> Digits.Number) -> Type:
  @+weight: Nat -> @+value: Digits.Number ->
    {mass(scale(weight,value)) == Nat.mul(weight,mass(value)) : Nat}

def contribution(+depth: Nat,+at: U32,+index: Nat,+cells: Nat,weight: Nat,amount: Nat) -> Nat:
  Bool.pick(Nat,Mask.same_address(depth,U32.from_nat(Nat.add(index,cells)),at),Nat.mul(weight,amount),0n)

def count(+depth: Nat,+at: U32,+index: Nat,+amount: Nat,terms: +List<Count.Term>) -> Nat:
  match terms:
    case Nil{}: 0n
    case Con{Count.Term{cells,weight},rest}:
      Nat.add(contribution(depth,at,index,cells,weight,amount),count(depth,at,index,amount,rest))

# Guarantees: scattering a source coefficient adds its exact weighted row choices at the observed destination, preserving table depth.
# Why it matters: the occupied-cell table can be connected to polynomial convolution through the actual native writes.
law codec_roof_lower_scatter_with_exact:
  for ~add: Digits.Number -> Digits.Number -> Digits.Number
  for ~scaled: Nat -> Digits.Number -> Digits.Number
  for ~mass: Digits.Number -> Nat
  for ~sum: Additive(~mass,~add)
  for ~scale: Scaled(~mass,~scaled)
  for +terms: +List<Count.Term>
  for +index: Nat
  for +amount: Digits.Number
  for table: Array<Digits.Number>
  for +depth: Nat
  for +at: U32
  for +initial: Nat
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for known: Ready(~mass,depth,at,initial,table)
  Ready(~mass,depth,at,Nat.add(initial,count(depth,at,index,mass(amount),terms)),Count.scatter_with(~add,~scaled,terms,index,amount,table))

# Guarantees: the default native scatter has the same weighted observation under the additive and scale equations.
# Why it matters: the verified loop is the one used by the production roof coefficient builder.
law codec_roof_lower_scatter_exact:
  for ~mass: Digits.Number -> Nat
  for ~sum: Additive(~mass,~Digits.add)
  for ~scale: Scaled(~mass,~Digits.scale_weight)
  for +terms: +List<Count.Term>
  for +index: Nat
  for +amount: Digits.Number
  for table: Array<Digits.Number>
  for +depth: Nat
  for +at: U32
  for +initial: Nat
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for known: Ready(~mass,depth,at,initial,table)
  Ready(~mass,depth,at,Nat.add(initial,count(depth,at,index,mass(amount),terms)),Count.scatter(terms,index,amount,table))
