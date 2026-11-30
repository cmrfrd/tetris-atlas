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
import ./CodecRoofTerminalObservation.bend as Bin
import ./CodecRoofWholeSourceLaws.bend as Whole

# 164. The last native column observes the same continuation score

def Count(~join: Merge.CoefficientJoin(),~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +pass: Choice.Pass,+raw: +List<Upper.Byte>,source: Merge.Layer,+fuel: Nat,+initial: Nat,table: Array<Digits.Number>) -> Data:
  Choice.Pass{+layout,+shapes,+cap,+border,+holes,+odd,+read} = pass
  Terminal.NativeTotal(~mass,Choice.depth(pass),read,Nat.add(initial,
      Whole.layer_before(~Bin.Bin,~mass,~Bin.score,~project,~Groups.representative,
        Whole.Column{Bin.Bin{cap,border,holes,odd},cap,Upper.Stage{raw,shapes}},source)),
    Merge.scan_layer(~join,~project,layout,raw,shapes,cap,border,source,fuel,Merge.Last{table}))

# Guarantees: a completed final scan adds the preceding source layer's continuation count to the selected histogram bin.
# Why it matters: this is the last stage of the same backwards recurrence used by the native middle stages.
law codec_roof_completed_terminal_score:
  for ~join: Merge.CoefficientJoin()
  for ~mass: Digits.Number -> Nat
  for ~project: Upper.Cursor -> Merge.Key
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
  Count(~join,~mass,~project,Choice.Pass{Merge.layout_limited(depth,allowance),shapes,cap,border,wanted,odd,read},raw,source,fuel,initial,table)
