import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./CodecRoofBandDigitsLaws.bend as Normal
import ./CodecRoofBandFoldDigitsLaws.bend as Fold
import ./CodecRoofBinDigitsLaws.bend as Bins
import ./CodecRoofHistogramDigitsLaws.bend as Histogram
import ./CodecRoofLowerDigitsLaws.bend as Lower

# 303. Digit normalization through a counted-charge scan

def Scaled(~radix: Nat) -> Type:
  @+ways: Nat -> @+value: Digits.Number -> {Nat.is_le(ways,240n) == True{} : Bool} ->
  Normal.Normal(radix,value) -> Normal.Normal(radix,Digits.scale_weight(ways,value))

# Guarantees: the charged stage preserves normalized digits in both forms
# of destination when the original option list has at most 240 entries.
# Why it matters: the final histogram can be used in native lower-row
# multiplication and in canonical prefix comparisons.
law codec_roof_charged_stage_digits_normal:
  for ~radix: Nat
  for ~scale: Scaled(~radix)
  for ~merge: Bins.Each(~radix,~Weights.native_add)
  for ~add: Lower.Added(~radix,~Digits.add)
  for source: Merge.Layer
  for +options: +List<Upper.Byte>
  for +depth: Nat
  for +allowance: Nat
  for +shapes: +List<Game.Shape>
  for +cap: Nat
  for +border: Frontier.Border
  for +fuel: Nat
  for target: Merge.Target
  for depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  for fit: {Nat.is_le(List.length(&2,Upper.Byte,options),240n) == True{} : Bool}
  for prior: Histogram.LayerNormal(radix,source)
  for checked: Histogram.TargetNormal(radix,target)
  Histogram.MeteredNormal(radix,Merge.scan_charged(Merge.layout_limited(depth,allowance),options,shapes,cap,border,source,fuel,target))

# Guarantees: the initialized charged scheduler stores normalized digits in
# every returned histogram term.
# Why it matters: the lower-band multiplication can consume the actual sparse terms.
law codec_roof_charged_masked_spectrum_normal:
  for ~radix: Nat
  for ~scale: Scaled(~radix)
  for ~merge: Bins.Each(~radix,~Weights.native_add)
  for ~add: Lower.Added(~radix,~Digits.add)
  for +base: Nat
  for +same: {base == radix : Nat}
  for +fixed: +List<Count.Fixed>
  for +ones: U32
  for +zeros: U32
  for +depth: Nat
  for +allowance: Nat
  for +cap: Nat
  for +fuel: Nat
  for +plans: +List<+List<Game.Shape>>
  for +border: Frontier.Border
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for one: Normal.Normal(base,Digits.single(1n))
  Fold.Ready(base,Merge.begin(~Merge.scan_charged,~Merge.relaxed_key,Bound.columns(fixed,ones,zeros),
    Merge.layout_limited(depth,allowance),cap,fuel,Frontier.Plan{plans,border}))
