import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofNativePrefix.bend as Prefix
import ./CodecRoofReferenceMergeLaws.bend as Weighted
import ./CodecRoofReferenceSumLaws.bend as RefSum
import ./CodecRoofTermSelectLaws.bend as Sparse
import ./CodecRoofSpanWrite.bend as Read
import ./CodecRoofTermsLaws.bend as Terms

# 185. Weighted agreement on completed native prefix runs

def NativeBins(~mass: Digits.Number -> Nat,~prefix: +List<Bool>,~depth: Nat,~allowance: Nat,~cap: Nat,~fuel: Nat) -> Type:
  @+holes: Nat -> @+odd: Bool -> @+within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool} ->
  Sparse.BinMass(~mass,holes,odd,Prefix.count(prefix,cap,holes,odd,Frontier.compile()),Prefix.spectrum(prefix,depth,allowance,cap,fuel))

def read(+address: U32,table: Array<Nat>) -> Nat:
  Read.value(Nat,Array.get(Nat,table,address))

def ReferenceBins(~prefix: +List<Bool>,~cap: Nat) -> Type:
  @+holes: Nat -> @+odd: Bool -> @+within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool} ->
  {read(U32.from_nat(Bucket.slot(holes,odd)),Prefix.reference(prefix,cap)) == Prefix.count(prefix,cap,holes,odd,Frontier.compile()) : Nat}

def Agrees(~mass: Digits.Number -> Nat,~lift: Nat -> Digits.Number,
  +prefix: +List<Bool>,+cap: Nat,+domain: Sum.Domain,spectrum: Merge.Spectrum) -> Type:
  match spectrum:
    case Merge.Cutoff{_,_}: Unit
    case Merge.Closed{terms,_,_}:
      {Weighted.tally(~mass,domain,terms,Digits.NumberZero{}) ==
        Weighted.tally(~mass,domain,RefSum.readout(~lift,Prefix.reference(prefix,cap),cap),Digits.NumberZero{}) : Nat}

# Guarantees: every completed production prefix scan has the same weighted count as the native reference readout when both report the direct count at each reserved label.
# Why it matters: the exact per-label results can be composed independently of the scheduler's allowance or fuel and cutoffs never carry an equality claim.
law codec_roof_completed_prefix_band_agrees:
  for ~mass: Digits.Number -> Nat
  for ~lift: Nat -> Digits.Number
  for ~exact: @+n: Nat -> {mass(lift(1n+n)) == 1n+n : Nat}
  for ~deposit: @+pass: Bool -> @+a: Digits.Number -> @+b: Digits.Number ->
    {mass(Count.finish_one(pass,b,a)) == Nat.add(mass(a),Bool.pick(Nat,pass,mass(b),0n)) : Nat}
  for ~combine: @+prior: Digits.Number -> @+upper: Digits.Number -> @+lower: Digits.Number ->
    {mass(Band.accumulate(prior,upper,lower)) == Nat.add(mass(prior),Nat.mul(mass(upper),mass(lower))) : Nat}
  for ~prefix: +List<Bool>
  for ~depth: Nat
  for ~allowance: Nat
  for ~cap: Nat
  for ~fuel: Nat
  for ~native_bins: NativeBins(~mass,~prefix,~depth,~allowance,~cap,~fuel)
  for ~reference_bins: ReferenceBins(~prefix,~cap)
  for +domain: Sum.Domain
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  Agrees(~mass,~lift,prefix,cap,domain,Prefix.spectrum(prefix,depth,allowance,cap,fuel))

def ReceiptAgrees(~mass: Digits.Number -> Nat,~lift: Nat -> Digits.Number,+prefix: +List<Bool>,+cap: Nat,
  +domain: Sum.Domain,+fuel: Nat,spectrum: Merge.Spectrum,report: Merge.Report) -> Type:
  match spectrum report:
    case Merge.Cutoff{remaining,peak} Merge.Report{Upper.Deferred{},spent,reported_peak}:
      {spent == Nat.sub(fuel,remaining) : Nat} & {reported_peak == peak : Merge.Sizes}
    case Merge.Closed{_,remaining,peak} Merge.Report{Upper.Exact{result},spent,reported_peak}:
      {mass(result) == Weighted.tally(~mass,domain,RefSum.readout(~lift,Prefix.reference(prefix,cap),cap),Digits.NumberZero{}) : Nat} &
      ({spent == Nat.sub(fuel,remaining) : Nat} & {reported_peak == peak : Merge.Sizes})
    case _ _: Empty

# Guarantees: a completed weighted comparison transfers to the actual merge receipt, while a cutoff returns Deferred with the scheduler's work and peak sizes.
# Why it matters: consumers of the native count can use the exact value only after the scheduler has completed.
law codec_roof_prefix_band_receipt_agrees:
  for ~mass: Digits.Number -> Nat
  for ~lift: Nat -> Digits.Number
  for +prefix: +List<Bool>
  for +cap: Nat
  for +domain: Sum.Domain
  for +fuel: Nat
  for +spectrum: Merge.Spectrum
  for counts: Agrees(~mass,~lift,prefix,cap,domain,spectrum)
  ReceiptAgrees(~mass,~lift,prefix,cap,domain,fuel,spectrum,Merge.join_count(spectrum,Sum.cache(domain),fuel))
