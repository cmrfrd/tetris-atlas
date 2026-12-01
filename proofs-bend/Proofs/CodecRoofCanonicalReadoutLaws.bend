import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofCorrectionCountLaws.bend as Schedule
import ./CodecRoofLayoutWeightLaws.bend as Layout
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial

# 278. Weighted roof layouts of a compiled prefix

# Guarantees: the explicit weighted layout count and the direct weighted traversal agree for every compiled prefix.
# Why it matters: the proof connects each observed label to the number of actual upper layouts and sums every valid hole and parity label.
law codec_roof_canonical_layout_weight_exact:
  for +model: Polynomial.Polynomial
  for +prefix: +List<Bool>
  for +cap: Nat
  {Layout.layout_total(prefix,model,120n,cap,2n,1n+Nat.min(70n,cap),0n,0n) ==
    Schedule.weighted_schedule(model,cap,Frontier.compile(),Upper.masks(10n,prefix)) : Nat}
