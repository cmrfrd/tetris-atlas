import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecArrayUpdate.bend as View
import ./CodecRoofBandPairsLaws.bend as Pairs
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofReferenceSumLaws.bend as Reference
import ./CodecRoofTermSelectLaws.bend as Sparse
import ./CodecRoofTermsLaws.bend as Native

# 183. Equal weighted totals for native and reference histograms

def bin(+tree: View.Tree<Digits.Number>,+holes: Nat,odd: Bool) -> Digits.Number:
  Native.at(tree,Bucket.slot(holes,odd))

def SameBins(~mass: Digits.Number -> Nat,+native: View.Tree<Digits.Number>,+reference: View.Tree<Nat>,count: Nat,+holes: Nat) -> Data:
  match count:
    case 0n: Unit
    case 1n+k:
      Sigma<&2,&2,{mass(bin(native,holes,False{})) == Reference.bin(reference,holes,False{}) : Nat},_ =>
        Sigma<&2,&2,{mass(bin(native,holes,True{})) == Reference.bin(reference,holes,True{}) : Nat},_ =>
          SameBins(~mass,native,reference,k,1n+holes)>>

# Guarantees: exact label-wise agreement suffices to identify the total of all native sparse terms with the reference dot product.
# Why it matters: both zero suppression and different representations of the same count preserve the exclusion count.
law codec_roof_merge_terms_total:
  for ~mass: Digits.Number -> Nat
  for +domain: Sum.Domain
  for +native: View.Tree<Digits.Number>
  for +reference: View.Tree<Nat>
  for +count: Nat
  for +holes: Nat
  for +rest: +List<Band.Upper>
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for same: SameBins(~mass,native,reference,count,holes)
  {Sum.total(~mass,domain,Native.paired_terms(count,native,holes,rest)) ==
    Reference.score(~mass,domain,reference,count,holes,Sum.total(~mass,domain,rest)) : Nat}

def BinLookups(~mass: Digits.Number -> Nat,~native: View.Tree<Digits.Number>,~reference: View.Tree<Nat>,~cap: Nat) -> Type:
  @+holes: Nat -> @+odd: Bool -> @+within: {Nat.is_le(holes,Native.max_holes(cap)) == True{} : Bool} ->
  {mass(Sparse.lookup(holes,odd,Native.paired_terms(1n+Native.max_holes(cap),native,0n,[]))) ==
    Reference.bin(reference,holes,odd) : Nat}

# Guarantees: the complete paired native readout agrees bin by bin whenever its sparse lookups equal the reference counts.
# Why it matters: the production scheduler proves a lookup equation for each reserved label, which can supply the entire weighted sum.
law codec_roof_merge_bins_from_lookup:
  for ~mass: Digits.Number -> Nat
  for ~native: View.Tree<Digits.Number>
  for ~reference: View.Tree<Nat>
  for ~cap: Nat
  for ~known: BinLookups(~mass,~native,~reference,~cap)
  SameBins(~mass,native,reference,1n+Native.max_holes(cap),0n)

def native_readout(table: Array<Digits.Number>,cap: Nat) -> +List<Band.Upper>:
  Merge.terms(Nat.sub(Upper.spectrum_slots(cap),1n),0n,Array.get(Digits.Number,table,0),[])

def tally(~mass: Digits.Number -> Nat,+domain: Sum.Domain,upper: +List<Band.Upper>,initial: Digits.Number) -> Nat:
  Pairs.result_mass(~mass,Band.sum(upper,Sum.cache(domain),initial))

# Guarantees: the actual native and reference histogram readouts give equal valued results through the native lower-band fold.
# Why it matters: once each reserved count agrees, the weighted prefix comparison needs no agreement on the underlying arrays or digit representation.
law codec_roof_reference_merge_sum_agrees:
  for ~mass: Digits.Number -> Nat
  for ~lift: Nat -> Digits.Number
  for ~exact: @+n: Nat -> {mass(lift(1n+n)) == 1n+n : Nat}
  for ~deposit: @+pass: Bool -> @+a: Digits.Number -> @+b: Digits.Number ->
    {mass(Count.finish_one(pass,b,a)) == Nat.add(mass(a),Bool.pick(Nat,pass,mass(b),0n)) : Nat}
  for ~combine: @+prior: Digits.Number -> @+upper: Digits.Number -> @+lower: Digits.Number ->
    {mass(Band.accumulate(prior,upper,lower)) == Nat.add(mass(prior),Nat.mul(mass(upper),mass(lower))) : Nat}
  for +native: View.Tree<Digits.Number>
  for +reference: View.Tree<Nat>
  for +domain: Sum.Domain
  for +cap: Nat
  for +initial: Digits.Number
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for same: SameBins(~mass,native,reference,1n+Native.max_holes(cap),0n)
  {tally(~mass,domain,native_readout(View.build(Digits.Number,native),cap),initial) ==
    tally(~mass,domain,Reference.readout(~lift,View.build(Nat,reference),cap),initial) : Nat}
