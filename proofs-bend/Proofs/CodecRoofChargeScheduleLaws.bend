import Base
import ../Tetris/CodecRoofBound.bend as Mask
import ../Tetris/CodecRoofCount.bend as Prefix
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./CodecRoofDirectStepLaws.bend as Step
import ./CodecRoofBackwardModel.bend as Model
import ./CodecRoofLayerLaws.bend as Ready
import ./CodecRoofLayerSupportLaws.bend as Support
import ./CodecRoofScheduleBytesLaws.bend as Bytes
import ./CodecRoofScheduleLaws.bend as Schedule
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofTermSelectLaws.bend as Sparse

import ./CodecRoofChargeReferenceLaws.bend as Reference

# 300. The charged scheduler continuation count

def Count(~mass: Digits.Number -> Nat,
  +depth: Nat,+allowance: Nat,+query: Bin.Bin,+stages: +List<Upper.Stage>,source: Merge.Layer,+fuel: Nat,+peak: Merge.Sizes) -> Data:
  Bin.Bin{cap,border,holes,odd} = query
  Sparse.BinMass(~mass,holes,odd,Step.amount(~mass,~Merge.relaxed_key,~Groups.representative,query,stages,source),
    Merge.layers(~Merge.scan_charged,stages,Merge.layout_limited(depth,allowance),cap,border,source,fuel,peak))

# Guarantees: every completed native schedule returns the exact weighted backward count at a reserved bin.
# Why it matters: each layer reduces the problem to one column on the preceding layer and preserves both certificates.
law codec_roof_charged_schedule_score:
  for ~mass: Digits.Number -> Nat
  for ~scales: Reference.ExactScale(~mass)
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for ~merge_sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Weights.native_add(0n,a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for +depth: Nat
  for +allowance: Nat
  for +cap: Nat
  for +border: Frontier.Border
  for +holes: Nat
  for +odd: Bool
  for +stages: +List<Upper.Stage>
  for +limit: Nat
  for source: Merge.Layer
  for +fuel: Nat
  for +peak: Merge.Sizes
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool}
  for +bounded: Bytes.StageFit(stages)
  for +fits: Schedule.Fits(limit,stages)
  for +ready: Ready.Ready(depth,source)
  for +support: Support.LayerSupport(limit,source)
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  Count(~mass,depth,allowance,Bin.Bin{cap,border,holes,odd},stages,source,fuel,peak)

# Guarantees: a completed native prefix query reports the backward count of a single empty history at every reserved bin.
# Why it matters: no hypothesis about a hand-built starting layer is needed at the production entry point.
law codec_roof_charged_prefix_score:
  for ~mass: Digits.Number -> Nat
  for ~scales: Reference.ExactScale(~mass)
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for ~merge_sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Weights.native_add(0n,a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for +depth: Nat
  for +allowance: Nat
  for +cap: Nat
  for +border: Frontier.Border
  for +holes: Nat
  for +odd: Bool
  for +prefix: +List<Bool>
  for +plans: +List<+List<Game.Shape>>
  for +fuel: Nat
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool}
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for unit: {mass(Digits.single(1n)) == 1n : Nat}
  Sparse.BinMass(~mass,holes,odd,
    Model.fixed_score(~Merge.relaxed_key,~Groups.representative,Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans))(
      Bin.Bin{cap,border,holes,odd},Merge.relaxed_key(Upper.initial()),0n,False{}),
    Merge.begin(~Merge.scan_charged,~Merge.relaxed_key,Upper.columns(Upper.masks(10n,prefix)),
      Merge.layout_limited(depth,allowance),cap,fuel,Frontier.Plan{plans,border}))

# Guarantees: a completed native relaxed merge on the actual forced-row options reports the exact backward count for each reserved bin.
# Why it matters: this is the scheduler result used by the production row leaf, including all of its pruning and bounded-table behavior.
law codec_roof_charged_masked_score:
  for ~mass: Digits.Number -> Nat
  for ~scales: Reference.ExactScale(~mass)
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for ~merge_sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Weights.native_add(0n,a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for +depth: Nat
  for +allowance: Nat
  for +cap: Nat
  for +border: Frontier.Border
  for +holes: Nat
  for +odd: Bool
  for +fixed: +List<Prefix.Fixed>
  for +ones: U32
  for +zeros: U32
  for +plans: +List<+List<Game.Shape>>
  for +fuel: Nat
  for +width: {Nat.is_le(List.length(&2,Prefix.Fixed,fixed),10n) == True{} : Bool}
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool}
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for unit: {mass(Digits.single(1n)) == 1n : Nat}
  Sparse.BinMass(~mass,holes,odd,
    Model.fixed_score(~Merge.relaxed_key,~Groups.representative,Upper.stages(Mask.columns(fixed,ones,zeros),plans))(
      Bin.Bin{cap,border,holes,odd},Merge.relaxed_key(Upper.initial()),0n,False{}),
    Merge.begin(~Merge.scan_charged,~Merge.relaxed_key,Mask.columns(fixed,ones,zeros),
      Merge.layout_limited(depth,allowance),cap,fuel,Frontier.Plan{plans,border}))
