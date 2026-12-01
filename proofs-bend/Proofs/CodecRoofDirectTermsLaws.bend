import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecArrayUpdate.bend as View
import ./CodecRoofNativePrefix.bend as Prefix
import ./CodecRoofReferenceTermsLaws.bend as Ref
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLayoutWeightLaws.bend as Weighted
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofTermsLaws.bend as Terms

# 250. Physical weights of the direct upper histogram

def terms(+base: Nat,+prefix: +List<Bool>,cap: Nat) -> +List<Band.Upper>:
  Upper.spectrum(base,Upper.columns(Upper.masks(10n,prefix)),cap)

def SpectrumView(-base: Nat,-prefix: +List<Bool>,-cap: Nat) -> Type:
  Sigma<&1,&1,View.Tree<Nat>,tree =>
    {View.build(Nat,tree) == Prefix.reference(prefix,cap) : Array<Nat>} &
    {terms(base,prefix,cap) == Ref.paired_terms(~Digits.from_nat_at,base,1n+Terms.max_holes(cap),tree,0n,[]) : +List<Band.Upper>}>

# Guarantees: the direct spectrum reads each labelled bin from the same raw reference histogram, with its chosen radix.
# Why it matters: the native traversal can be verified while the digit radix is still symbolic.
law codec_roof_direct_upper_view:
  for +base: Nat
  for +prefix: +List<Bool>
  for +cap: Nat
  SpectrumView(base,prefix,cap)

# Guarantees: weighting the actual direct upper histogram gives the physical upper-layout count at each hole and parity label times its lower-board weight.
# Why it matters: the direct branch needs no argument about bounded scheduling or sparse merge addition.
law codec_roof_direct_upper_weights:
  for ~mass: Digits.Number -> Nat
  for ~base: Nat
  for ~lift_exact: Sum.PositiveLift(~mass,~(n => Digits.from_nat_at(base,n)))
  for +prefix: +List<Bool>
  for +model: Polynomial.Polynomial
  for +area: Nat
  for +cap: Nat
  for +modulus: Nat
  {Budget.total(~mass,model,area,cap,modulus,terms(base,prefix,cap)) ==
    Weighted.layout_total(prefix,model,area,cap,modulus,1n+Terms.max_holes(cap),0n,0n) : Nat}
