import Base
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

# 167. Continuation counts through the native roof scheduler

def Count(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +depth: Nat,+allowance: Nat,+query: Bin.Bin,+stages: +List<Upper.Stage>,source: Merge.Layer,+fuel: Nat,+peak: Merge.Sizes) -> Data:
  Bin.Bin{cap,border,holes,odd} = query
  Sparse.BinMass(~mass,holes,odd,Step.amount(~mass,~project,~Groups.representative,query,stages,source),
    Merge.layers(~Merge.scan_layer(~Weights.add,~project),stages,Merge.layout_limited(depth,allowance),cap,border,source,fuel,peak))

# Guarantees: every completed native schedule returns the exact weighted backward count at a reserved bin.
# Why it matters: each layer reduces the problem to one column on the preceding layer and preserves both certificates.
law codec_roof_native_schedule_score:
  for ~mass: Digits.Number -> Nat
  for ~project: Upper.Cursor -> Merge.Key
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
  Count(~mass,~project,depth,allowance,Bin.Bin{cap,border,holes,odd},stages,source,fuel,peak)

# Guarantees: a completed native prefix query reports the backward count of a single empty history at every reserved bin.
# Why it matters: no hypothesis about a hand-built starting layer is needed at the production entry point.
law codec_roof_native_prefix_score:
  for ~mass: Digits.Number -> Nat
  for ~project: Upper.Cursor -> Merge.Key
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
    Model.fixed_score(~project,~Groups.representative,Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans))(
      Bin.Bin{cap,border,holes,odd},project(Upper.initial()),0n,False{}),
    Merge.begin(~Merge.scan_layer(~Weights.add,~project),~project,Upper.columns(Upper.masks(10n,prefix)),
      Merge.layout_limited(depth,allowance),cap,fuel,Frontier.Plan{plans,border}))
