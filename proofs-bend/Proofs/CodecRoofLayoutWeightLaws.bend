import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofNativePrefix.bend as Prefix
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofTermSelectLaws.bend as Sparse
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofUpperWordsLaws.bend as Words

# 210. Physical layouts in the packed upper spectrum

def address(+holes: Nat,odd: Bool) -> U32:
  U32.from_nat(Bucket.slot(holes,odd))

def layouts(+prefix: +List<Bool>,+cap: Nat,+holes: Nat,+odd: Bool) -> +List<Words.Layout()>:
  Words.from_prefix(prefix,cap,address(holes,odd),Frontier.compile())

def size(+prefix: +List<Bool>,+cap: Nat,+holes: Nat,+odd: Bool) -> Nat:
  List.length(&2,Words.Layout(),layouts(prefix,cap,holes,odd))

def query(+cap: Nat,+holes: Nat,+odd: Bool) -> Raw.Query:
  Words.prefix_query(cap,address(holes,odd),Frontier.compile())

def direct(+prefix: +List<Bool>,+cap: Nat,+holes: Nat,+odd: Bool) -> Nat:
  Prefix.count(prefix,cap,holes,odd,Frontier.compile())

# Guarantees: shared reference histogram reads convert the packed continuation count into the number of qualifying physical layouts.
# Why it matters: the scheduler and direct reference proofs can be checked independently and composed at one reserved label.
law codec_roof_packed_bin_counts_layouts:
  for ~mass: Digits.Number -> Nat
  for +prefix: +List<Bool>
  for +depth: Nat
  for +allowance: Nat
  for +cap: Nat
  for +holes: Nat
  for +odd: Bool
  for +fuel: Nat
  for reference: Raw.Ready(query(cap,holes,odd),direct(prefix,cap,holes,odd),Prefix.reference(prefix,cap))
  for packed: Sparse.BinMass(~mass,holes,odd,direct(prefix,cap,holes,odd),Prefix.spectrum(prefix,depth,allowance,cap,fuel))
  Sparse.BinMass(~mass,holes,odd,size(prefix,cap,holes,odd),Prefix.spectrum(prefix,depth,allowance,cap,fuel))

def weight(+model: Polynomial.Polynomial,+area: Nat,+cap: Nat,+modulus: Nat,+holes: Nat,odd: Bool) -> Nat:
  Budget.every(model,area,area,0n,holes,Terms.parity(odd),cap,modulus)

def add_layouts(+prefix: +List<Bool>,+model: Polynomial.Polynomial,+area: Nat,+cap: Nat,+modulus: Nat,+holes: Nat,+odd: Bool,prior: Nat) -> Nat:
  Nat.add(Nat.mul(size(prefix,cap,holes,odd),weight(model,area,cap,modulus,holes,odd)),prior)

def layout_total(+prefix: +List<Bool>,+model: Polynomial.Polynomial,+area: Nat,+cap: Nat,+modulus: Nat,
  count: Nat,+holes: Nat,prior: Nat) -> Nat:
  match count:
    case 0n: prior
    case 1n++k:
      layout_total(prefix,model,area,cap,modulus,k,1n+holes,
        add_layouts(prefix,model,area,cap,modulus,holes,True{},
          add_layouts(prefix,model,area,cap,modulus,holes,False{},prior)))

def Held(~mass: Digits.Number -> Nat,~prefix: +List<Bool>,~cap: Nat,~spectrum: Merge.Spectrum) -> Type:
  @+holes: Nat -> @+odd: Bool -> @+within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool} ->
    Sparse.BinMass(~mass,holes,odd,size(prefix,cap,holes,odd),spectrum)

def Agrees(~mass: Digits.Number -> Nat,+prefix: +List<Bool>,+model: Polynomial.Polynomial,
  +area: Nat,+cap: Nat,+modulus: Nat,spectrum: Merge.Spectrum) -> Data:
  match spectrum:
    case Merge.Cutoff{_,_}: Unit
    case Merge.Closed{terms,_,_}:
      {Budget.total(~mass,model,area,cap,modulus,terms) ==
        layout_total(prefix,model,area,cap,modulus,1n+Terms.max_holes(cap),0n,0n) : Nat}

def ReferenceCounts(~prefix: +List<Bool>,~cap: Nat) -> Type:
  @+holes: Nat -> @+odd: Bool -> @+within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool} ->
    Raw.Ready(query(cap,holes,odd),direct(prefix,cap,holes,odd),Prefix.reference(prefix,cap))

def PackedCounts(~mass: Digits.Number -> Nat,~prefix: +List<Bool>,~cap: Nat,~spectrum: Merge.Spectrum) -> Type:
  @+holes: Nat -> @+odd: Bool -> @+within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool} ->
    Sparse.BinMass(~mass,holes,odd,direct(prefix,cap,holes,odd),spectrum)

# Guarantees: exact physical cardinalities at the reserved labels make the completed native dot product equal the explicit layout-weight sum.
# Why it matters: omitted zero terms, bucket order and cutoffs preserve the semantics needed by the whole-board exclusion count.
law codec_roof_packed_joint_layout_total:
  for ~mass: Digits.Number -> Nat
  for ~prefix: +List<Bool>
  for ~depth: Nat
  for ~allowance: Nat
  for ~cap: Nat
  for ~fuel: Nat
  for ~reference: ReferenceCounts(~prefix,~cap)
  for ~packed: PackedCounts(~mass,~prefix,~cap,~Prefix.spectrum(prefix,depth,allowance,cap,fuel))
  for +model: Polynomial.Polynomial
  for +area: Nat
  for +modulus: Nat
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  Agrees(~mass,prefix,model,area,cap,modulus,Prefix.spectrum(prefix,depth,allowance,cap,fuel))

def Receipt(~mass: Digits.Number -> Nat,-layouts: Nat,+fuel: Nat,spectrum: Merge.Spectrum,-report: Merge.Report) -> Type:
  match spectrum:
    case Merge.Cutoff{remaining,peak}:
      {report == Merge.Report{Upper.Deferred{},Nat.sub(fuel,remaining),peak} : Merge.Report}
    case Merge.Closed{_,remaining,peak}:
      Sigma<&1,&1,Digits.Number,n =>
        {report == Merge.Report{Upper.Exact{n},Nat.sub(fuel,remaining),peak} : Merge.Report} &
        {mass(n) == layouts : Nat}>

# Guarantees: an exact native joint-budget receipt and weighted layout agreement give an exact physical layout receipt, preserving the work and peak counters.
# Why it matters: the production lower-band receipt can be combined with the packed-layout theorem without rechecking both implementations in one entry.
law codec_roof_layout_receipt:
  for ~mass: Digits.Number -> Nat
  for +prefix: +List<Bool>
  for +model: Polynomial.Polynomial
  for +area: Nat
  for +cap: Nat
  for +modulus: Nat
  for +fuel: Nat
  for spectrum: Merge.Spectrum
  for -report: Merge.Report
  for weighted: Agrees(~mass,prefix,model,area,cap,modulus,spectrum)
  for native: Budget.Receipt(~mass,model,area,cap,modulus,fuel,spectrum,report)
  Receipt(~mass,layout_total(prefix,model,area,cap,modulus,1n+Terms.max_holes(cap),0n,0n),fuel,spectrum,report)
