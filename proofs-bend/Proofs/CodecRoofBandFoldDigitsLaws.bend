import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecArrayUpdate.bend as View
import ./CodecArrayAllLaws.bend as All
import ./CodecDigitsLaws.bend as Values
import ./CodecWideSelectLaws.bend as Wide
import ./CodecRoofBandDigitsLaws.bend as DigitsProof
import ./CodecDigitSubtract.bend as Sub
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofLowerDigitsLaws.bend as Lower

# 266. Normalized coefficients through native roof-band accumulation

def Fold(~T: Type,+base: Nat,-cache: T,-result: T & Digits.Number) -> Type:
  Sigma<&1,&1,Digits.Number,n => {result == (cache,n) : T & Digits.Number} & DigitsProof.Normal(base,n)>

def Terms(+base: Nat,items: +List<Band.Upper>) -> Type:
  match items:
    case Nil{}: Unit
    case Con{Band.Upper{_,_,ways},rest}: DigitsProof.Normal(base,ways) & Terms(base,rest)

def Deposit(~base: Nat) -> Type:
  @+pass: Bool -> @+prior: Digits.Number -> @+amount: Digits.Number ->
    DigitsProof.Normal(base,prior) -> DigitsProof.Normal(base,amount) ->
    DigitsProof.Normal(base,Count.finish_one_at(pass,Digits.lower_quota(),Digits.upper_quota(),amount,prior))

def Combine(~base: Nat,~step: Digits.Number -> Digits.Number -> Digits.Number -> Digits.Number) -> Type:
  @+prior: Digits.Number -> @+ways: Digits.Number -> @+weight: Digits.Number ->
    DigitsProof.Normal(base,prior) -> DigitsProof.Normal(base,ways) -> DigitsProof.Normal(base,weight) ->
    DigitsProof.Normal(base,step(prior,ways,weight))

# Guarantees: the segmented native lower lookup preserves the cache and returns normalized digits if every coefficient it can read is normalized.
# Why it matters: the native weighted sum can reuse its coefficient array with the same invariant at every upper label.
law codec_roof_band_weight_normal:
  for ~base: Nat
  for ~deposit: Deposit(~base)
  for +tree: View.Tree<Digits.Number>
  for coefficients: All.All(~Digits.Number,~DigitsProof.Normal,base,View.build(Digits.Number,tree))
  for +area: Nat
  for +cap: Nat
  for +modulus: Nat
  for +holes: Nat
  for +cells: Nat
  Fold(~Band.Cache,base,Sum.cache(Sum.Domain{area,cap,modulus,tree}),
    Band.weight(Sum.cache(Sum.Domain{area,cap,modulus,tree}),holes,cells))

# Guarantees: the native band sum preserves the coefficient cache and returns normalized digits from normalized coefficients, labels and initial sum.
# Why it matters: only the source coefficient invariants and a comparison bound remain to make the joined result canonical within its public limb limit.
law codec_roof_band_sum_normal:
  for +tree: View.Tree<Digits.Number>
  for coefficients: All.All(~Digits.Number,~DigitsProof.Normal,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),View.build(Digits.Number,tree))
  for +area: Nat
  for +cap: Nat
  for +modulus: Nat
  for +items: +List<Band.Upper>
  for +initial: Digits.Number
  for terms_ok: Terms(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),items)
  for initial_ok: DigitsProof.Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),initial)
  Fold(~Band.Cache,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Sum.cache(Sum.Domain{area,cap,modulus,tree}),
    Band.sum(items,Sum.cache(Sum.Domain{area,cap,modulus,tree}),initial))

def Ready(+base: Nat,spectrum: Merge.Spectrum) -> Type:
  match spectrum:
    case Merge.Cutoff{_,_}: Unit
    case Merge.Closed{items,_,_}: Terms(base,items)

def Output(+base: Nat,receipt: Upper.Receipt) -> Data:
  match receipt:
    case Upper.Exact{digits}: DigitsProof.Normal(base,digits)
    case _: Unit

# Guarantees: the exact result of joining a completed native spectrum has normalized digits under the coefficient and label invariants.
# Why it matters: the actual join receipt carries the invariant needed by canonical digit comparison and subtraction.
law codec_roof_join_count_normal:
  for +tree: View.Tree<Digits.Number>
  for coefficients: All.All(~Digits.Number,~DigitsProof.Normal,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),View.build(Digits.Number,tree))
  for +area: Nat
  for +cap: Nat
  for +modulus: Nat
  for spectrum: Merge.Spectrum
  for +fuel: Nat
  for ready: Ready(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),spectrum)
  Output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    Bound.result(Merge.join_count(spectrum,Sum.cache(Sum.Domain{area,cap,modulus,tree}),fuel)))

# Guarantees: the actual native join returns normalized digits from a normalized cache and spectrum.
# Why it matters: a freshly built cache can feed the join through its own array snapshot.
law codec_roof_join_cache_normal:
  for cache: Band.Cache
  for spectrum: Merge.Spectrum
  for +fuel: Nat
  for lower: Lower.Cache(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Some{cache})
  for upper: Ready(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),spectrum)
  Output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Bound.result(Merge.join_count(spectrum,cache,fuel)))

# Guarantees: an exact normalized count within a canonical upper bound fits that bound's limb budget.
# Why it matters: a structural prefix capacity can supply the public limb bound for the smaller excluded count.
law codec_roof_normal_count_weight:
  for +quota: Nat
  for +limbs: Nat
  for +number: Digits.Number
  for +bound: Digits.Number
  for +count: Nat
  for normal: DigitsProof.Normal(1n+quota,number)
  for bound_ok: Sub.Valid(1n+quota,limbs,bound)
  for +exact: {Values.value(1n+quota,number) == count : Nat}
  for below: {Nat.is_le(count,Values.value(1n+quota,bound)) == True{} : Bool}
  Wide.Weight(1n+quota,limbs,number,count)
