import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofBackwardModel.bend as Backward
import ./CodecRoofForwardProjection.bend as Projection
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRepresentativeLaws.bend as Rep
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofTermSelectLaws.bend as Sparse

# 258. Physical multiplicities of the relaxed upper bins

def physical(+bin: Bin.Bin,+schedule: +List<Upper.Stage>) -> Nat:
  Relaxed.mass(Relaxed.from_stages(Relaxed.Label{bin},schedule))

type Wall<-border: Frontier.Border> is Data:
  Wall{catalog: +List<Game.Piece>,same: {Rep.border(Frontier.assemble(catalog)) == border : Frontier.Border}}

def Certified(+border: Frontier.Border,+schedule: +List<Upper.Stage>) -> Data:
  Sigma<&2,&2,Wall<border>,_ => Projection.Gates(schedule)>

# Guarantees: the production compiler supplies all interior and edge geometry certificates for any option schedule.
# Why it matters: the bin comparison applies directly to every forced-row masked schedule.
law codec_roof_relaxed_compiled_geometry:
  for +options: +List<+List<Upper.Byte>>
  for +catalog: +List<Game.Piece>
  Certified(Rep.border(Frontier.assemble(catalog)),Upper.stages(options,Rep.checks(Frontier.assemble(catalog))))

# Guarantees: the relaxed backward model counts physical words in each hole and parity bin of a certified schedule.
# Why it matters: geometry representatives and dropping row summaries preserve the physical multiplicity of every reserved bin.
law codec_roof_relaxed_bin_words:
  for +schedule: +List<Upper.Stage>
  for +bin: Bin.Bin
  for +ready: Certified(Bin.border(bin),schedule)
  {Backward.fixed_score(~Merge.relaxed_key,~Groups.representative,schedule)(
      bin,Merge.relaxed_key(Upper.initial()),0n,False{}) ==
    physical(bin,schedule) : Nat}

# Guarantees: every reserved bin in a completed native masked spectrum equals the number of corresponding physical upper words under the digit-addition premises.
# Why it matters: the lower-band join can use native multiplicities of physical layouts, including omitted bins with zero mass.
law codec_roof_native_masked_physical_bin:
  for ~mass: Digits.Number -> Nat
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for ~merge_sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Weights.native_add(0n,a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for +depth: Nat
  for +allowance: Nat
  for +cap: Nat
  for +border: Frontier.Border
  for +holes: Nat
  for +odd: Bool
  for +fixed: +List<Count.Fixed>
  for +ones: U32
  for +zeros: U32
  for +plans: +List<+List<Game.Shape>>
  for +fuel: Nat
  for +ready: Certified(border,Upper.stages(Bound.columns(fixed,ones,zeros),plans))
  for +width: {Nat.is_le(List.length(&2,Count.Fixed,fixed),10n) == True{} : Bool}
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool}
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for unit: {mass(Digits.single(1n)) == 1n : Nat}
  Sparse.BinMass(~mass,holes,odd,
    physical(Bin.Bin{cap,border,holes,odd},Upper.stages(Bound.columns(fixed,ones,zeros),plans)),
    Merge.begin(~Merge.scan_layer(~Weights.add,~Merge.relaxed_key),~Merge.relaxed_key,Bound.columns(fixed,ones,zeros),
      Merge.layout_limited(depth,allowance),cap,fuel,Frontier.Plan{plans,border}))
