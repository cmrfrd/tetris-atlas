import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/Game.bend as Game
import ./CodecRoofGroupsLaws.bend as Fit
import ./CodecRoofLayerLaws.bend as Ready
import ./CodecRoofLayerSupportLaws.bend as Support
import ./CodecRoofTerminalChoiceMassLaws.bend as Choice
import ./CodecRoofTerminalMassLaws.bend as Terminal
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofWholeSourceLaws.bend as Whole
import ./CodecRoofTermSelectLaws.bend as Sparse
import ./CodecRoofTermsLaws.bend as Terms

import ./CodecRoofChargeReferenceLaws.bend as Reference

# 299. Whole-source counts from the charged terminal stage

def Count(~mass: Digits.Number -> Nat,
  +pass: Choice.Pass,+raw: +List<Upper.Byte>,source: Merge.Layer,+fuel: Nat,+initial: Nat,table: Array<Digits.Number>) -> Data:
  Choice.Pass{+layout,+shapes,+cap,+border,+holes,+odd,+read} = pass
  Terminal.NativeTotal(~mass,Choice.depth(pass),read,Nat.add(initial,
      Whole.layer_before(~Bin.Bin,~mass,~Bin.score,~Merge.relaxed_key,~Groups.representative,
        Whole.Column{Bin.Bin{cap,border,holes,odd},cap,Upper.Stage{raw,shapes}},source)),
    Merge.scan_charged(layout,raw,shapes,cap,border,source,fuel,Merge.Last{table}))

# Guarantees: a completed final scan adds the preceding source layer's continuation count to the selected histogram bin.
# Why it matters: this is the last stage of the same backwards recurrence used by the native middle stages.
law codec_roof_charged_completed_terminal:
  for ~mass: Digits.Number -> Nat
  for ~scales: Reference.ExactScale(~mass)
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for +depth: Nat
  for +allowance: Nat
  for +shapes: +List<Game.Shape>
  for +cap: Nat
  for +border: Frontier.Border
  for +raw: +List<Upper.Byte>
  for +wanted: Nat
  for +odd: Bool
  for +read: U32
  for +fuel: Nat
  for +limit: Nat
  for +initial: Nat
  for source: Merge.Layer
  for table: Array<Digits.Number>
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +ready: Ready.Ready(depth,source)
  for valid: Choice.Domain(Choice.Pass{Merge.layout_limited(depth,allowance),shapes,cap,border,wanted,odd,read})
  for support: Support.LayerSupport(limit,source)
  for upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool}
  for fit: Fit.BytesFit(7n,raw)
  for known: Terminal.HistogramTotal(~mass,Terminal.native_depth(cap),read,initial,table)
  Count(~mass,Choice.Pass{Merge.layout_limited(depth,allowance),shapes,cap,border,wanted,odd,read},raw,source,fuel,initial,table)

def FinalCount(~mass: Digits.Number -> Nat,
  +depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,+raw: +List<Upper.Byte>,+shapes: +List<Game.Shape>,
  +holes: Nat,+odd: Bool,+fuel: Nat,+peak: Merge.Sizes,source: Merge.Layer) -> Data:
  Sparse.BinMass(~mass,holes,odd,
    Whole.layer_before(~Bin.Bin,~mass,~Bin.score,~Merge.relaxed_key,~Groups.representative,
      Whole.Column{Bin.Bin{cap,border,holes,odd},cap,Upper.Stage{raw,shapes}},source),
    Merge.layers(~Merge.scan_charged,[Upper.Stage{raw,shapes}],Merge.layout_limited(depth,allowance),cap,border,source,fuel,peak))

# Guarantees: the final-only native scheduler returns the pulled-back source count at each reserved label on completion.
# Why it matters: induction on the schedule can use this exact sparse-spectrum result as its base case.
law codec_roof_charged_final_spectrum:
  for ~mass: Digits.Number -> Nat
  for ~scales: Reference.ExactScale(~mass)
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for +depth: Nat
  for +allowance: Nat
  for +shapes: +List<Game.Shape>
  for +cap: Nat
  for +border: Frontier.Border
  for +raw: +List<Upper.Byte>
  for +holes: Nat
  for +odd: Bool
  for +fuel: Nat
  for +peak: Merge.Sizes
  for +limit: Nat
  for source: Merge.Layer
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool}
  for +ready: Ready.Ready(depth,source)
  for support: Support.LayerSupport(limit,source)
  for upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool}
  for fit: Fit.BytesFit(7n,raw)
  for zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  FinalCount(~mass,depth,allowance,cap,border,raw,shapes,holes,odd,fuel,peak,source)
