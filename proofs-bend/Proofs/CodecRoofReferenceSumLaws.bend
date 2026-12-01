import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecArrayUpdate.bend as View
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofReferenceTermsLaws.bend as Terms
import ./CodecRoofTermsLaws.bend as Native

# 182. Weighted totals of natural reference bins

def contribution(~mass: Digits.Number -> Nat,+domain: Sum.Domain,+holes: Nat,odd: Bool,amount: Nat,rest: Nat) -> Nat:
  Nat.add(Nat.mul(amount,Sum.lower(~mass,domain,holes,Native.parity(odd))),rest)

def bin(+tree: View.Tree<Nat>,+holes: Nat,odd: Bool) -> Nat:
  Terms.at(tree,Bucket.slot(holes,odd))

def score(~mass: Digits.Number -> Nat,+domain: Sum.Domain,+tree: View.Tree<Nat>,count: Nat,+holes: Nat,prior: Nat) -> Nat:
  match count:
    case 0n: prior
    case 1n+k:
      score(~mass,domain,tree,k,1n+holes,
        contribution(~mass,domain,holes,True{},bin(tree,holes,True{}),
          contribution(~mass,domain,holes,False{},bin(tree,holes,False{}),prior)))

# Guarantees: the paired reference terms have exactly the weighted total of their original natural bins when the conversion preserves positive counts.
# Why it matters: the benchmark reference can be compared against the natural counting model even though the lower fold consumes wide digits.
law codec_roof_reference_terms_total:
  for ~mass: Digits.Number -> Nat
  for ~lift: Nat -> Digits.Number
  for ~exact: @+n: Nat -> {mass(lift(1n+n)) == 1n+n : Nat}
  for +domain: Sum.Domain
  for +tree: View.Tree<Nat>
  for +count: Nat
  for +holes: Nat
  for +rest: +List<Band.Upper>
  {Sum.total(~mass,domain,Terms.paired_terms(~lift,count,tree,holes,rest)) ==
    score(~mass,domain,tree,count,holes,Sum.total(~mass,domain,rest)) : Nat}

def readout(~lift: Nat -> Digits.Number,table: Array<Nat>,cap: Nat) -> +List<Band.Upper>:
  Upper.terms_with(~lift,Nat.sub(Upper.spectrum_slots(cap),1n),0n,Array.get(Nat,table,0),[])

def ReferenceTotal(~mass: Digits.Number -> Nat,~lift: Nat -> Digits.Number,
  -table: Array<Nat>,+domain: Sum.Domain,+cap: Nat,+initial: Digits.Number) -> Type:
  Sigma<&1,&1,View.Tree<Nat>,tree =>
    ({View.build(Nat,tree) == table : Array<Nat>} &
    Sum.Counted(~Band.Cache,~mass,Sum.cache(domain),Band.sum(readout(~lift,table,cap),Sum.cache(domain),initial),
      Nat.add(mass(initial),score(~mass,domain,tree,1n+Native.max_holes(cap),0n,0n))))>

# Guarantees: reading the reference array and folding its terms in the native lower band returns its natural weighted total and preserves the cache.
# Why it matters: this carries counts from the original histogram through zero suppression, digit conversion and the native product sum.
law codec_roof_reference_band_sum_exact:
  for ~mass: Digits.Number -> Nat
  for ~lift: Nat -> Digits.Number
  for ~exact: @+n: Nat -> {mass(lift(1n+n)) == 1n+n : Nat}
  for ~deposit: @+pass: Bool -> @+a: Digits.Number -> @+b: Digits.Number ->
    {mass(Count.finish_one(pass,b,a)) == Nat.add(mass(a),Bool.pick(Nat,pass,mass(b),0n)) : Nat}
  for ~combine: @+prior: Digits.Number -> @+upper: Digits.Number -> @+lower: Digits.Number ->
    {mass(Band.accumulate(prior,upper,lower)) == Nat.add(mass(prior),Nat.mul(mass(upper),mass(lower))) : Nat}
  for table: Array<Nat>
  for +domain: Sum.Domain
  for +cap: Nat
  for +initial: Digits.Number
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  ReferenceTotal(~mass,~lift,table,domain,cap,initial)
