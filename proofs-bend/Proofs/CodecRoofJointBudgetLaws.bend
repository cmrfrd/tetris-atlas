import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecPacked.bend as Packed
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Bits.bend as Bits
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofPhysicalRowLaws.bend as Row
import ./CodecRoofBandBudgetLaws.bend as Budget
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofWeightedPolynomialLaws.bend as Native

# 202. Whole-board budget for the segmented roof join

def accepts(+lower_area: Nat,+upper_holes: Nat,+lower_cells: Nat,+upper_cells: Nat,+cap: Nat,+modulus: Nat) -> Bool:
  Bool.and(Nat.is_le(Nat.add(upper_holes,Nat.sub(lower_area,lower_cells)),cap),
    Nat.is_eq(Nat.mod(Nat.add(upper_cells,lower_cells),modulus),0n))

def selected(+model: Polynomial.Polynomial,+area: Nat,+index: Nat,+holes: Nat,+cells: Nat,+cap: Nat,+modulus: Nat) -> Nat:
  Bool.pick(Nat,accepts(area,holes,index,cells,cap,modulus),Polynomial.coefficient(model,index),0n)

def every(+model: Polynomial.Polynomial,+area: Nat,left: Nat,+index: Nat,+holes: Nat,+cells: Nat,+cap: Nat,+modulus: Nat) -> Nat:
  match left:
    case 0n: selected(model,area,index,holes,cells,cap,modulus)
    case 1n+k: Nat.add(selected(model,area,index,holes,cells,cap,modulus),every(model,area,k,1n+index,holes,cells,cap,modulus))

def total(~mass: Digits.Number -> Nat,+model: Polynomial.Polynomial,+area: Nat,+cap: Nat,+modulus: Nat,upper: +List<Band.Upper>) -> Nat:
  match upper:
    case Nil{}: 0n
    case Con{Band.Upper{holes,cells,ways},rest}:
      Nat.add(Nat.mul(mass(ways),every(model,area,area,0n,holes,cells,cap,modulus)),total(~mass,model,area,cap,modulus,rest))

# Guarantees: scanning only the native lower segment gives the same weight as scanning all populations and filtering by the combined budget.
# Why it matters: the early cutoff never removes a lower layout that can join the supplied upper label.
law codec_roof_lower_full_budget_exact:
  for +model: Polynomial.Polynomial
  for +area: Nat
  for +cap: Nat
  for +modulus: Nat
  for +holes: Nat
  for +cells: Nat
  {Native.lower(model,area,cap,modulus,holes,cells) == every(model,area,area,0n,holes,cells,cap,modulus) : Nat}

# Guarantees: the native weighted dot product is the full sum over lower populations admitted by the joint budget.
# Why it matters: any exact upper histogram can be composed with a lower-board count using a single whole-board gate.
law codec_roof_join_full_budget_sum:
  for ~mass: Digits.Number -> Nat
  for +model: Polynomial.Polynomial
  for +area: Nat
  for +cap: Nat
  for +modulus: Nat
  for +upper: +List<Band.Upper>
  {Native.total(~mass,model,area,cap,modulus,upper) == total(~mass,model,area,cap,modulus,upper) : Nat}

# Guarantees: with both band populations in their hulls, the optimized lower gate can use only the upper parity and still enforce the exact total holes and physical occupied-cell parity.
# Why it matters: the production width-ten join needs neither the full upper population nor the full upper hull area in its label.
law codec_roof_pair_physical_budget:
  for +upper_area: Nat
  for +lower_area: Nat
  for +upper_cells: Nat
  for +lower_cells: Nat
  for +cap: Nat
  for upper_fits: {Nat.is_le(upper_cells,upper_area) == True{} : Bool}
  for lower_fits: {Nat.is_le(lower_cells,lower_area) == True{} : Bool}
  {Budget.split_accept(lower_area,Nat.sub(upper_area,upper_cells),lower_cells,Nat.mod(upper_cells,2n),cap,2n) ==
    Bool.and(Nat.is_le(Nat.sub(Nat.add(upper_area,lower_area),Nat.add(upper_cells,lower_cells)),cap),
      Nat.is_eq(Nat.mod(Nat.add(upper_cells,lower_cells),2n),0n)) : Bool}

def ResultValue(~mass: Digits.Number -> Nat,+expected: Nat,receipt: Upper.Receipt) -> Data:
  match receipt:
    case Upper.Exact{digits}: {mass(digits) == expected : Nat}
    case _: Unit

def Counted(~mass: Digits.Number -> Nat,-expected: Nat,+fuel: Nat,spectrum: Merge.Spectrum,-report: Merge.Report) -> Type:
  match spectrum:
    case Merge.Cutoff{remaining,peak}:
      {report == Merge.Report{Upper.Deferred{},Nat.sub(fuel,remaining),peak} : Merge.Report}
    case Merge.Closed{_,remaining,peak}:
      Sigma<&1,&1,Digits.Number,n =>
        {report == Merge.Report{Upper.Exact{n},Nat.sub(fuel,remaining),peak} : Merge.Report} &
        {mass(n) == expected : Nat}>

def Receipt(~mass: Digits.Number -> Nat,+model: Polynomial.Polynomial,+area: Nat,+cap: Nat,+modulus: Nat,+fuel: Nat,
  spectrum: Merge.Spectrum,-report: Merge.Report) -> Type:
  match spectrum:
    case Merge.Closed{terms,remaining,peak}:
      Counted(~mass,total(~mass,model,area,cap,modulus,terms),fuel,Merge.Closed{terms,remaining,peak},report)
    case Merge.Cutoff{remaining,peak}:
      Counted(~mass,0n,fuel,Merge.Cutoff{remaining,peak},report)

# Guarantees: the production receipt for supplied upper counts is exactly the weighted count of lower assembly buckets admitted by the joint budget.
# Why it matters: the remaining upper counting proof can plug into a full-board hole and parity specification instead of the optimized segment traversal.
law codec_roof_join_assembly_budget_receipt:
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
  for +scope: {Nat.is_le(Packed.slot_depth(1n+Native.area(rows,width)),31n) == True{} : Bool}
  for +slots_fit: {Nat.is_le(1n+Native.area(rows,width),Bits.word_range(Packed.slot_depth(1n+Native.area(rows,width)))) == True{} : Bool}
  for +room: {Nat.is_le(Nat.mul(rows,width),Bits.word_range(Packed.slot_depth(1n+Native.area(rows,width)))) == True{} : Bool}
  for valid: Row.ValidRows(rows,fixed)
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for +one: {mass(Digits.single(1n)) == 1n : Nat}
  Receipt(~mass,Assembly.assembled_model(rows,width,fixed),Native.area(rows,width),cap,Native.modulus(width),fuel,spectrum,
    Merge.join_count(spectrum,Native.prepared(rows,width,cap,fixed),fuel))
