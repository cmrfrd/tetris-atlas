import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecPacked.bend as Packed
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Bits.bend as Bits
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofPopulationLaws.bend as Population
import ./CodecRoofPhysicalRowLaws.bend as Physical

# 193. Polynomial weights and the native segmented dot product

def cell(+model: Polynomial.Polynomial,+index: Nat,+need: Nat,+cells: Nat,+modulus: Nat) -> Nat:
  Bool.pick(Nat,Count.accept_segment(index,need,cells,modulus),Polynomial.coefficient(model,index),0n)

def segment(+model: Polynomial.Polynomial,left: Nat,+index: Nat,+need: Nat,+cells: Nat,+modulus: Nat) -> Nat:
  match left:
    case 0n: cell(model,index,need,cells,modulus)
    case 1n+k: Nat.add(cell(model,index,need,cells,modulus),segment(model,k,1n+index,need,cells,modulus))

def lower(+model: Polynomial.Polynomial,+area: Nat,+cap: Nat,+modulus: Nat,+holes: Nat,+cells: Nat) -> Nat:
  +need = Band.required_lower(area,cap,holes)
  Bool.pick(Nat,Nat.is_le(holes,cap),segment(model,Nat.sub(area,need),need,need,cells,modulus),0n)

def total(~mass: Digits.Number -> Nat,+model: Polynomial.Polynomial,+area: Nat,+cap: Nat,+modulus: Nat,upper: +List<Band.Upper>) -> Nat:
  match upper:
    case Nil{}: 0n
    case Con{Band.Upper{holes,cells,ways},rest}:
      Nat.add(Nat.mul(mass(ways),lower(model,area,cap,modulus,holes,cells)),total(~mass,model,area,cap,modulus,rest))

def area(+rows: Nat,+width: Nat) -> Nat:
  Nat.mul(width,rows)

def modulus(width: Nat) -> Nat:
  Catalog.cell_modulus(Nat.mod(width,4n))

def lower_product(+rows: Nat,+width: Nat,+fixed: +List<Count.Fixed>) -> Polynomial.Polynomial:
  Polynomial.product(~Population.population_factor,rows,width,1n+area(rows,width),fixed,Polynomial.EmptyBand{})

def prepared(+rows: Nat,+width: Nat,cap: Nat,+fixed: +List<Count.Fixed>) -> Band.Cache:
  Band.Cache{area(rows,width),cap,modulus(width),Count.coefficients(rows,width,area(rows,width),fixed)}

def ready(+width: Nat,+height: Nat,+maximum: Nat,+cap: Nat,+rows: Nat,+fixed: +List<Count.Fixed>) -> Bool:
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{width,height},maximum,cap}
  Bool.and(Bool.and(Catalog.valid(key),Nat.is_le(rows,maximum)),
    Bool.and(Nat.is_eq(List.length(&2,Count.Fixed,fixed),width),Band.consistent(Factors.window(rows),fixed)))

# Guarantees: for a valid key and consistent lower masks of the right width, the production builder returns the cache used in the polynomial join law.
# Why it matters: the lower-band statement applies at the actual builder call with its normal validation.
law codec_roof_band_build_population_cache:
  for +width: Nat
  for +height: Nat
  for +maximum: Nat
  for +cap: Nat
  for +rows: Nat
  for +fixed: +List<Count.Fixed>
  for valid: {ready(width,height,maximum,cap,rows,fixed) == True{} : Bool}
  {Band.build(Catalog.CodecKey{Catalog.Dimensions{width,height},maximum,cap},rows,fixed) ==
    Some{prepared(rows,width,cap,fixed)} : Maybe<&1,Band.Cache>}

# Guarantees: the native sum over supplied upper labels preserves the freshly prepared cache and uses the exact row-polynomial weights under the stated arithmetic and address premises.
# Why it matters: this removes the native array from the lower count in the upper/lower dot product while retaining the production fold.
law codec_roof_band_sum_population_polynomial:
  for ~mass: Digits.Number -> Nat
  for ~add: Scatter.Additive(~mass,~Digits.add)
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for ~deposit: Sum.Deposit(~mass)
  for ~combine: Sum.Combine(~mass)
  for +rows: Nat
  for +width: Nat
  for +cap: Nat
  for +fixed: +List<Count.Fixed>
  for +upper: +List<Band.Upper>
  for +prior: Digits.Number
  for +scope: {Nat.is_le(Packed.slot_depth(1n+area(rows,width)),31n) == True{} : Bool}
  for +slots_fit: {Nat.is_le(1n+area(rows,width),Bits.word_range(Packed.slot_depth(1n+area(rows,width)))) == True{} : Bool}
  for +room: {Nat.is_le(Nat.mul(rows,width),Bits.word_range(Packed.slot_depth(1n+area(rows,width)))) == True{} : Bool}
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for +one: {mass(Digits.single(1n)) == 1n : Nat}
  Sum.Counted(~Band.Cache,~mass,prepared(rows,width,cap,fixed),Band.sum(upper,prepared(rows,width,cap,fixed),prior),
    Nat.add(mass(prior),total(~mass,lower_product(rows,width,fixed),area(rows,width),cap,modulus(width),upper)))

def Joined(~mass: Digits.Number -> Nat,+model: Polynomial.Polynomial,+area: Nat,+cap: Nat,+modulus: Nat,+fuel: Nat,
  spectrum: Merge.Spectrum,-report: Merge.Report) -> Type:
  match spectrum:
    case Merge.Closed{upper,remaining,peak}:
      Sigma<&1,&1,Digits.Number,n =>
        {report == Merge.Report{Upper.Exact{n},Nat.sub(fuel,remaining),peak} : Merge.Report} &
        {mass(n) == total(~mass,model,area,cap,modulus,upper) : Nat}>
    case Merge.Cutoff{remaining,peak}:
      {report == Merge.Report{Upper.Deferred{},Nat.sub(fuel,remaining),peak} : Merge.Report}

# Guarantees: a closed spectrum joined with the freshly prepared lower band reports the polynomial dot product under the stated arithmetic and address premises, and a cutoff remains deferred.
# Why it matters: callers can transfer the mathematical weight to the production receipt while retaining its work and peak counters.
law codec_roof_join_population_polynomial:
  for ~mass: Digits.Number -> Nat
  for ~add: Scatter.Additive(~mass,~Digits.add)
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for ~deposit: Sum.Deposit(~mass)
  for ~combine: Sum.Combine(~mass)
  for +rows: Nat
  for +width: Nat
  for +cap: Nat
  for +fixed: +List<Count.Fixed>
  for +spectrum: Merge.Spectrum
  for +fuel: Nat
  for +scope: {Nat.is_le(Packed.slot_depth(1n+area(rows,width)),31n) == True{} : Bool}
  for +slots_fit: {Nat.is_le(1n+area(rows,width),Bits.word_range(Packed.slot_depth(1n+area(rows,width)))) == True{} : Bool}
  for +room: {Nat.is_le(Nat.mul(rows,width),Bits.word_range(Packed.slot_depth(1n+area(rows,width)))) == True{} : Bool}
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for +one: {mass(Digits.single(1n)) == 1n : Nat}
  Joined(~mass,lower_product(rows,width,fixed),area(rows,width),cap,modulus(width),fuel,spectrum,
    Merge.join_count(spectrum,prepared(rows,width,cap,fixed),fuel))

# Guarantees: the production 12-by-10 lower band satisfies the join's address bounds, with the digit equations as the remaining arithmetic premises.
# Why it matters: callers using the 20-by-10 roof codec can apply the receipt law without proving capacity for each prefix.
law codec_roof_join_standard_population_polynomial:
  for ~mass: Digits.Number -> Nat
  for ~add: Scatter.Additive(~mass,~Digits.add)
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for ~deposit: Sum.Deposit(~mass)
  for ~combine: Sum.Combine(~mass)
  for +cap: Nat
  for +fixed: +List<Count.Fixed>
  for +spectrum: Merge.Spectrum
  for +fuel: Nat
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for +one: {mass(Digits.single(1n)) == 1n : Nat}
  Joined(~mass,lower_product(12n,10n,fixed),area(12n,10n),cap,modulus(10n),fuel,spectrum,
    Merge.join_count(spectrum,prepared(12n,10n,cap,fixed),fuel))

def physical_lower(+rows: Nat,+width: Nat,+fixed: +List<Count.Fixed>) -> Polynomial.Polynomial:
  Physical.product(rows,width,1n+area(rows,width),fixed,Polynomial.EmptyBand{})

# Guarantees: for consistent lower-row constraints, every completed production join uses the lower product of physically enumerated row words.
# Why it matters: the reported count can be compared to a board language that starts from the positioned prefix masks rather than population summaries.
law codec_roof_join_physical_rows:
  for ~mass: Digits.Number -> Nat
  for ~add: Scatter.Additive(~mass,~Digits.add)
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for ~deposit: Sum.Deposit(~mass)
  for ~combine: Sum.Combine(~mass)
  for +rows: Nat
  for +width: Nat
  for +cap: Nat
  for +fixed: +List<Count.Fixed>
  for +spectrum: Merge.Spectrum
  for +fuel: Nat
  for +scope: {Nat.is_le(Packed.slot_depth(1n+area(rows,width)),31n) == True{} : Bool}
  for +slots_fit: {Nat.is_le(1n+area(rows,width),Bits.word_range(Packed.slot_depth(1n+area(rows,width)))) == True{} : Bool}
  for +room: {Nat.is_le(Nat.mul(rows,width),Bits.word_range(Packed.slot_depth(1n+area(rows,width)))) == True{} : Bool}
  for valid: Physical.ValidRows(rows,fixed)
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for +one: {mass(Digits.single(1n)) == 1n : Nat}
  Joined(~mass,physical_lower(rows,width,fixed),area(rows,width),cap,modulus(width),fuel,spectrum,
    Merge.join_count(spectrum,prepared(rows,width,cap,fixed),fuel))
