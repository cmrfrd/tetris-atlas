import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecPacked.bend as Packed
import ../Tetris/CodecRoofCount.bend as Count
import ./Bits.bend as Bits
import ./CodecArrayAddressLaws.bend as ArrayModel
import ./CodecArrayUpdate.bend as View
import ./CodecRoofLowerAddressLaws.bend as Address
import ./CodecRoofLowerLayerLaws.bend as Layer
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofLowerSupportLaws.bend as Support
import ./CodecRoofRowFactor.bend as RowFactor
import ./CodecRoofPopulationLaws.bend as Population

# 191. Exact polynomial coefficients of the native lower sweep

type Polynomial is Data:
  EmptyBand{}
  Coefficients{values: +List<Nat>}

def at(index: Nat,values: +List<Nat>) -> Nat:
  match index values:
    case _ Nil{}: 0n
    case 0n Con{head,_}: head
    case 1n+k Con{_,tail}: at(k,tail)

def coefficient(polynomial: Polynomial,wanted: Nat) -> Nat:
  match polynomial:
    case EmptyBand{}: Support.empty_coefficient(wanted)
    case Coefficients{values}: at(wanted,values)

def convolve(+wanted: Nat,left: Nat,+index: Nat,+before: Polynomial,+terms: +List<Count.Term>) -> Nat:
  match left:
    case 0n: 0n
    case 1n+k:
      Nat.add(Address.count(wanted,index,coefficient(before,index),terms),
        convolve(wanted,k,1n+index,before,terms))

def row_coefficients(+slots: Nat,left: Nat,+index: Nat,+before: Polynomial,+terms: +List<Count.Term>) -> +List<Nat>:
  match left:
    case 0n: []
    case 1n+k:
      Con{convolve(index,slots,0n,before,terms),row_coefficients(slots,k,1n+index,before,terms)}

def append_row(+slots: Nat,before: Polynomial,terms: +List<Count.Term>) -> Polynomial:
  Coefficients{row_coefficients(slots,slots,0n,before,terms)}

def product(~factor: Nat -> Count.Row -> +List<Count.Term>,rows: Nat,+width: Nat,+slots: Nat,+columns: +List<Count.Fixed>,before: Polynomial) -> Polynomial:
  match rows:
    case 0n: before
    case 1n++k: product(~factor,k,width,slots,columns,append_row(slots,before,factor(width,Count.row_at(columns,k))))

def Agrees(~mass: Digits.Number -> Nat,left: Nat,+index: Nat,+tree: View.Tree<Digits.Number>,+model: Polynomial) -> Data:
  match left:
    case 0n: Unit
    case 1n+k:
      Sigma<&2,&2,{mass(Layer.coefficient(tree,index)) == coefficient(model,index) : Nat},_ =>
        Agrees(~mass,k,1n+index,tree,model)>

def Checked(~mass: Digits.Number -> Nat,+slots: Nat,+limit: Nat,+model: Polynomial,-table: Array<Digits.Number>) -> Type:
  Sigma<&1,&1,View.Tree<Digits.Number>,tree =>
    ({View.build(Digits.Number,tree) == table : Array<Digits.Number>} &
      (ArrayModel.AtDepth(Digits.Number,Packed.slot_depth(slots),table) &
        (Address.SourceSupport(~mass,limit,slots,0n,tree) & Agrees(~mass,slots,0n,tree,model))))>

# Guarantees: every logical coefficient of the native lower sweep equals the independent product of the corresponding row factors.
# Why it matters: the lower-band count can be reasoned about as a polynomial over occupied cells, without the native tables or their addresses.
law codec_roof_lower_coefficients_polynomial:
  for ~factor: Nat -> Count.Row -> +List<Count.Term>
  for ~factor_exact: RowFactor.Exact(~factor)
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
  Checked(~mass,1n+area,Nat.mul(rows,width),product(~factor,rows,width,1n+area,columns,EmptyBand{}),Count.coefficients(rows,width,area,columns))

# Guarantees: reading an in-range occupied-cell index in the native table returns its exact coefficient in the row polynomial.
# Why it matters: the weighted band read can use the natural polynomial directly at each eligible logical label.
law codec_roof_lower_coefficient_polynomial_at:
  for ~factor: Nat -> Count.Row -> +List<Count.Term>
  for ~factor_exact: RowFactor.Exact(~factor)
  for ~mass: Digits.Number -> Nat
  for ~sum: Scatter.Additive(~mass,~Digits.add)
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for +rows: Nat
  for +width: Nat
  for +area: Nat
  for +columns: +List<Count.Fixed>
  for +wanted: Nat
  for +scope: {Nat.is_le(Packed.slot_depth(1n+area),31n) == True{} : Bool}
  for +slots_fit: {Nat.is_le(1n+area,Bits.word_range(Packed.slot_depth(1n+area))) == True{} : Bool}
  for +room: {Nat.is_le(Nat.mul(rows,width),Bits.word_range(Packed.slot_depth(1n+area))) == True{} : Bool}
  for +inside: {Nat.is_le(1n+wanted,1n+area) == True{} : Bool}
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for +one: {mass(Digits.single(1n)) == 1n : Nat}
  {Scatter.read(~mass,U32.from_nat(wanted),Count.coefficients(rows,width,area,columns)) ==
    coefficient(product(~factor,rows,width,1n+area,columns,EmptyBand{}),wanted) : Nat}

# Guarantees: the exact native coefficient equals the natural row product with binomial weights for physical row populations.
# Why it matters: the composed proof supplies the row-factor equation and retains only the digit arithmetic and capacity premises.
law codec_roof_lower_population_polynomial_at:
  for ~mass: Digits.Number -> Nat
  for ~sum: Scatter.Additive(~mass,~Digits.add)
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for +rows: Nat
  for +width: Nat
  for +area: Nat
  for +columns: +List<Count.Fixed>
  for +wanted: Nat
  for +scope: {Nat.is_le(Packed.slot_depth(1n+area),31n) == True{} : Bool}
  for +slots_fit: {Nat.is_le(1n+area,Bits.word_range(Packed.slot_depth(1n+area))) == True{} : Bool}
  for +room: {Nat.is_le(Nat.mul(rows,width),Bits.word_range(Packed.slot_depth(1n+area))) == True{} : Bool}
  for +inside: {Nat.is_le(1n+wanted,1n+area) == True{} : Bool}
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for +one: {mass(Digits.single(1n)) == 1n : Nat}
  {Scatter.read(~mass,U32.from_nat(wanted),Count.coefficients(rows,width,area,columns)) ==
    coefficient(product(~Population.population_factor,rows,width,1n+area,columns,EmptyBand{}),wanted) : Nat}
