import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofCount.bend as Count
import ./Bits.bend as Bits
import ./CodecArrayUpdate.bend as View
import ./CodecRoofLowerAddressLaws.bend as Address
import ./CodecRoofLowerScatterLaws.bend as Scatter

# 189. Support of the lower coefficients before and after a row

def zeroes(depth: Nat) -> Array<Digits.Number>:
  Array.new(Digits.Number,depth,Digits.NumberZero{})

def seed(depth: Nat) -> Array<Digits.Number>:
  Array.set(Digits.Number,zeroes(depth),0,Digits.single(1n))

def empty_coefficient(wanted: Nat) -> Nat:
  match wanted:
    case 0n: 1n
    case 1n+k: 0n

def row_table(+depth: Nat,left: Nat,width: Nat,row: Count.Row,source: Array<Digits.Number>) -> Array<Digits.Number>:
  Count.layer(left,0n,Count.factor(width,row),(source,zeroes(depth)))

# Guarantees: a physical row's convolution is zero at and above its source support bound plus the row width.
# Why it matters: every positive term increases the occupied-cell count by strictly less than one row width.
law codec_roof_lower_row_count_past_support:
  for ~mass: Digits.Number -> Nat
  for +limit: Nat
  for +left: Nat
  for +index: Nat
  for +source: View.Tree<Digits.Number>
  for +width: Nat
  for +row: Count.Row
  for +wanted: Nat
  for +outside: {Nat.is_le(Nat.add(limit,width),wanted) == True{} : Bool}
  for supported: Address.SourceSupport(~mass,limit,left,index,source)
  {Address.layer_count(~mass,wanted,left,index,source,Count.factor(width,row)) == 0n : Nat}

# Guarantees: the real native sweep seed stores one at cell total zero and zero at every other logical slot.
# Why it matters: the convolution starts with exactly one empty band, with all reads within the table.
law codec_roof_lower_seed_exact:
  for ~mass: Digits.Number -> Nat
  for +depth: Nat
  for +wanted: Nat
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +inside: {Nat.is_le(1n+wanted,Bits.word_range(depth)) == True{} : Bool}
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for +one: {mass(Digits.single(1n)) == 1n : Nat}
  Scatter.Ready(~mass,depth,U32.from_nat(wanted),empty_coefficient(wanted),seed(depth))

# Guarantees: a fresh physical row layer has the exact logical convolution and preserves the table depth.
# Why it matters: source support and capacity suffice to remove masked address arithmetic from the native row result.
law codec_roof_lower_fresh_row_exact:
  for ~mass: Digits.Number -> Nat
  for ~sum: Scatter.Additive(~mass,~Digits.add)
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for +depth: Nat
  for +limit: Nat
  for +left: Nat
  for +source: View.Tree<Digits.Number>
  for +width: Nat
  for +row: Count.Row
  for +wanted: Nat
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +inside: {Nat.is_le(1n+wanted,Bits.word_range(depth)) == True{} : Bool}
  for +room: {Nat.is_le(Nat.add(limit,width),Bits.word_range(depth)) == True{} : Bool}
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for supported: Address.SourceSupport(~mass,limit,left,0n,source)
  Scatter.Ready(~mass,depth,U32.from_nat(wanted),Address.layer_count(~mass,wanted,left,0n,source,Count.factor(width,row)),
    row_table(depth,left,width,row,View.build(Digits.Number,source)))
