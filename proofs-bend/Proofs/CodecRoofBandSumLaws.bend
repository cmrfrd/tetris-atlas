import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecArrayUpdate.bend as ArrayView
import ./CodecArrayUpdateLaws.bend as ArrayModel

# 179. Lower-band weights and the native segmented dot product

type Domain is Data:
  Domain{area: Nat,cap: Nat,modulus: Nat,coefficients: ArrayView.Tree<Digits.Number>}

def cache(domain: Domain) -> Band.Cache:
  Domain{area,cap,modulus,coefficients} = domain
  Band.Cache{area,cap,modulus,ArrayView.build(Digits.Number,coefficients)}

def coefficient(+tree: ArrayView.Tree<Digits.Number>,+index: Nat) -> Digits.Number:
  ArrayView.viewed(Digits.Number,ArrayView.build(Digits.Number,tree),
    ArrayModel.extent(Digits.Number,ArrayView.build(Digits.Number,tree)),U32.from_nat(index))

def cell(~mass: Digits.Number -> Nat,+tree: ArrayView.Tree<Digits.Number>,
  +index: Nat,+need: Nat,+upper_cells: Nat,+modulus: Nat) -> Nat:
  Bool.pick(Nat,Count.accept_segment(index,need,upper_cells,modulus),mass(coefficient(tree,index)),0n)

def segment(~mass: Digits.Number -> Nat,+tree: ArrayView.Tree<Digits.Number>,left: Nat,
  +index: Nat,+need: Nat,+upper_cells: Nat,+modulus: Nat) -> Nat:
  match left:
    case 0n: cell(~mass,tree,index,need,upper_cells,modulus)
    case 1n+k: Nat.add(cell(~mass,tree,index,need,upper_cells,modulus),segment(~mass,tree,k,1n+index,need,upper_cells,modulus))

def lower(~mass: Digits.Number -> Nat,+domain: Domain,+holes: Nat,+cells: Nat) -> Nat:
  Domain{area,cap,modulus,tree} = domain
  +need = Band.required_lower(area,cap,holes)
  Bool.pick(Nat,Nat.is_le(holes,cap),segment(~mass,tree,Nat.sub(area,need),need,need,cells,modulus),0n)

def total(~mass: Digits.Number -> Nat,+domain: Domain,upper: +List<Band.Upper>) -> Nat:
  match upper:
    case Nil{}: 0n
    case Con{Band.Upper{holes,cells,ways},rest}:
      Nat.add(Nat.mul(mass(ways),lower(~mass,domain,holes,cells)),total(~mass,domain,rest))

def Counted(~T: Type,~mass: Digits.Number -> Nat,-original: T,-result: T & Digits.Number,-expected: Nat) -> Type:
  Sigma<&1,&1,Digits.Number,n => {result == (original,n) : T & Digits.Number} & {mass(n) == expected : Nat}>

def PositiveLift(~mass: Digits.Number -> Nat,~lift: Nat -> Digits.Number) -> Type:
  @+tail: Nat -> {mass(lift(1n+tail)) == 1n+tail : Nat}

def Deposit(~mass: Digits.Number -> Nat) -> Type:
  @+pass: Bool -> @+prior: Digits.Number -> @+amount: Digits.Number ->
    {mass(Count.finish_one_at(pass,Digits.lower_quota(),Digits.upper_quota(),amount,prior)) ==
      Nat.add(mass(prior),Bool.pick(Nat,pass,mass(amount),0n)) : Nat}

def Combine(~mass: Digits.Number -> Nat) -> Type:
  @+prior: Digits.Number -> @+a: Digits.Number -> @+b: Digits.Number ->
    {mass(Band.accumulate_at(Digits.lower_quota(),Digits.upper_quota(),prior,a,b)) ==
      Nat.add(mass(prior),Nat.mul(mass(a),mass(b))) : Nat}

# Guarantees: the native lower lookup returns its original coefficient cache and the sum of the eligible lower cells.
# Why it matters: each upper label has a fixed weight even when the native loop threads an affine cache through many labels.
law codec_roof_band_weight_exact:
  for ~mass: Digits.Number -> Nat
  for ~deposit: Deposit(~mass)
  for +domain: Domain
  for +holes: Nat
  for +cells: Nat
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  Counted(~Band.Cache,~mass,cache(domain),Band.weight(cache(domain),holes,cells),lower(~mass,domain,holes,cells))

# Guarantees: the actual native lower-band fold preserves its cache and computes the dot product of upper counts and eligible lower counts.
# Why it matters: once upper coefficient counts agree, the remaining comparison is a finite weighted sum over independent labels.
law codec_roof_band_sum_with_exact:
  for ~accumulate: Digits.Number -> Digits.Number -> Digits.Number -> Digits.Number
  for ~mass: Digits.Number -> Nat
  for ~deposit: Deposit(~mass)
  for ~combine: @+prior: Digits.Number -> @+upper: Digits.Number -> @+lower: Digits.Number ->
    {mass(accumulate(prior,upper,lower)) == Nat.add(mass(prior),Nat.mul(mass(upper),mass(lower))) : Nat}
  for +domain: Domain
  for +upper: +List<Band.Upper>
  for +initial: Digits.Number
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  Counted(~Band.Cache,~mass,cache(domain),Band.sum_with(~accumulate,upper,cache(domain),initial),Nat.add(mass(initial),total(~mass,domain,upper)))

# Guarantees: the production lower-band step gives the same weighted fold under its actual fused arithmetic equation.
# Why it matters: the optimized codec uses the generic weighted proof through its normal summation entry point.
law codec_roof_band_sum_exact:
  for ~mass: Digits.Number -> Nat
  for ~deposit: Deposit(~mass)
  for ~combine: Combine(~mass)
  for +domain: Domain
  for +upper: +List<Band.Upper>
  for +initial: Digits.Number
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  Counted(~Band.Cache,~mass,cache(domain),Band.sum(upper,cache(domain),initial),Nat.add(mass(initial),total(~mass,domain,upper)))
