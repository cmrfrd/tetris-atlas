import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecArrayUpdate.bend as View
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofTermsLaws.bend as Terms

# 180. Lower-band totals of paired upper spectra

def PairAgreement(~mass: Digits.Number -> Nat,+left: View.Tree<Digits.Number>,+right: View.Tree<Digits.Number>,count: Nat,+holes: Nat) -> Data:
  match count:
    case 0n: Unit
    case 1n+k:
      Sigma<&2,&2,{mass(Terms.at(left,Bucket.slot(holes,False{}))) == mass(Terms.at(right,Bucket.slot(holes,False{}))) : Nat},_ =>
        Sigma<&2,&2,{mass(Terms.at(left,Bucket.slot(holes,True{}))) == mass(Terms.at(right,Bucket.slot(holes,True{}))) : Nat},_ =>
          PairAgreement(~mass,left,right,k,1n+holes)>>

# Guarantees: the lower dot products of two paired readouts agree when their coefficients have the same mass at each reserved label.
# Why it matters: zero suppression and different digit representations cannot change the final prefix count once the label-wise counts agree.
law codec_roof_paired_band_total_agrees:
  for ~mass: Digits.Number -> Nat
  for +domain: Sum.Domain
  for +left: View.Tree<Digits.Number>
  for +right: View.Tree<Digits.Number>
  for +count: Nat
  for +holes: Nat
  for +left_rest: +List<Band.Upper>
  for +right_rest: +List<Band.Upper>
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for same: PairAgreement(~mass,left,right,count,holes)
  for rest: {Sum.total(~mass,domain,left_rest) == Sum.total(~mass,domain,right_rest) : Nat}
  {Sum.total(~mass,domain,Terms.paired_terms(count,left,holes,left_rest)) ==
    Sum.total(~mass,domain,Terms.paired_terms(count,right,holes,right_rest)) : Nat}

def result_mass(~mass: Digits.Number -> Nat,result: Band.Cache & Digits.Number) -> Nat:
  (_,value) = result
  mass(value)

def scored(~mass: Digits.Number -> Nat,+domain: Sum.Domain,+view: View.Tree<Digits.Number>,
  +count: Nat,+holes: Nat,+initial: Digits.Number) -> Nat:
  result_mass(~mass,Band.sum(Terms.paired_terms(count,view,holes,[]),Sum.cache(domain),initial))

# Guarantees: matching paired upper histograms give equal valued results through the production lower-band fold.
# Why it matters: this transports per-label upper verification through the actual codec's lower-band aggregation.
law codec_roof_paired_band_sum_agrees:
  for ~mass: Digits.Number -> Nat
  for ~deposit: @+pass: Bool -> @+a: Digits.Number -> @+b: Digits.Number ->
    {mass(Count.finish_one(pass,b,a)) == Nat.add(mass(a),Bool.pick(Nat,pass,mass(b),0n)) : Nat}
  for ~combine: @+prior: Digits.Number -> @+upper: Digits.Number -> @+lower: Digits.Number ->
    {mass(Band.accumulate(prior,upper,lower)) == Nat.add(mass(prior),Nat.mul(mass(upper),mass(lower))) : Nat}
  for +domain: Sum.Domain
  for +left: View.Tree<Digits.Number>
  for +right: View.Tree<Digits.Number>
  for +count: Nat
  for +holes: Nat
  for +initial: Digits.Number
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for same: PairAgreement(~mass,left,right,count,holes)
  {scored(~mass,domain,left,count,holes,initial) == scored(~mass,domain,right,count,holes,initial) : Nat}
