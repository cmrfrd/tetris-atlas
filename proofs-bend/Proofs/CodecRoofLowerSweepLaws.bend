import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecPacked.bend as Packed
import ../Tetris/CodecRoofCount.bend as Count
import ./Bits.bend as Bits
import ./CodecArrayAddressLaws.bend as ArrayModel
import ./CodecArrayUpdate.bend as View
import ./CodecRoofLowerAddressLaws.bend as Address
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofLowerSupportLaws.bend as Support

# 190. Support throughout the seeded native lower sweep

def Supported(~mass: Digits.Number -> Nat,+slots: Nat,+limit: Nat,-table: Array<Digits.Number>) -> Type:
  Sigma<&1,&1,View.Tree<Digits.Number>,tree =>
    ({View.build(Digits.Number,tree) == table : Array<Digits.Number>} &
      (ArrayModel.AtDepth(Digits.Number,Packed.slot_depth(slots),table) & Address.SourceSupport(~mass,limit,slots,0n,tree)))>

# Guarantees: the native sweep carries the source support forward by at most one width per remaining physical row.
# Why it matters: the induction uses each actual row factor and checks the address budget before continuing.
law codec_roof_lower_sweep_support:
  for ~mass: Digits.Number -> Nat
  for ~sum: Scatter.Additive(~mass,~Digits.add)
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for +rows: Nat
  for +width: Nat
  for +slots: Nat
  for +limit: Nat
  for +columns: +List<Count.Fixed>
  for +source: View.Tree<Digits.Number>
  for +scope: {Nat.is_le(Packed.slot_depth(slots),31n) == True{} : Bool}
  for +slots_fit: {Nat.is_le(slots,Bits.word_range(Packed.slot_depth(slots))) == True{} : Bool}
  for +room: {Nat.is_le(Nat.add(limit,Nat.mul(rows,width)),Bits.word_range(Packed.slot_depth(slots))) == True{} : Bool}
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for shape: ArrayModel.AtDepth(Digits.Number,Packed.slot_depth(slots),View.build(Digits.Number,source))
  for supported: Address.SourceSupport(~mass,limit,slots,0n,source)
  Supported(~mass,slots,Nat.add(limit,Nat.mul(rows,width)),Count.sweep(rows,width,slots,columns,View.build(Digits.Number,source)))

# Guarantees: every nonzero logical coefficient of the native seeded sweep lies within the number of rows times the row width.
# Why it matters: the same geometric budget makes every intermediate row convolution use exact logical addresses.
law codec_roof_lower_coefficients_support:
  for ~mass: Digits.Number -> Nat
  for ~sum: Scatter.Additive(~mass,~Digits.add)
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for +rows: Nat
  for +width: Nat
  for +area: Nat
  for +columns: +List<Count.Fixed>
  for +scope: {Nat.is_le(Packed.slot_depth(1n+area),31n) == True{} : Bool}
  for +slots_fit: {Nat.is_le(1n+area,Bits.word_range(Packed.slot_depth(1n+area))) == True{} : Bool}
  for +room: {Nat.is_le(Nat.mul(rows,width),Bits.word_range(Packed.slot_depth(1n+area))) == True{} : Bool}
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for +one: {mass(Digits.single(1n)) == 1n : Nat}
  Supported(~mass,1n+area,Nat.mul(rows,width),Count.coefficients(rows,width,area,columns))

# Guarantees: the actual 12-by-10 lower band has support bounded by cell total 120 at its production table depth.
# Why it matters: the default roof split supplies the proved address budget without a caller-supplied layout premise.
law codec_roof_lower_standard_support:
  for ~mass: Digits.Number -> Nat
  for ~sum: Scatter.Additive(~mass,~Digits.add)
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for +columns: +List<Count.Fixed>
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for +one: {mass(Digits.single(1n)) == 1n : Nat}
  Supported(~mass,121n,120n,Count.coefficients(12n,10n,120n,columns))
