import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./CodecRoofGroupMassLaws.bend as Plain
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofSpanObservation.bend as Source
import ./CodecRoofChargeReferenceLaws.bend as Reference
import ./CodecRoofLayerLaws.bend as Ready
import ./CodecRoofWholeSourceLaws.bend as Whole

# 296. Exact intermediate scans with counted roof charges

# Guarantees: a completed charged scan adds exactly the original-byte observation across the native occupied span.
# Why it matters: the faster row-correction backend can reuse the plain scan's reference recurrence.
law codec_roof_charged_scan_observation:
  for ~C: Data
  for ~mass: Digits.Number -> Nat
  for ~score: Label.Score(~C)
  for ~scales: Reference.ExactScale(~mass)
  for ~merge_add: Observe.JoinAdds(~C,~Weights.add,~Label.measure(~C,~mass,~score))
  for +context: C
  for +depth: Nat
  for +allowance: Nat
  for +cap: Nat
  for +shapes: +List<Game.Shape>
  for +border: Frontier.Border
  for +raw: +List<Upper.Byte>
  for source: Merge.Layer
  for target: Merge.Layer
  for +fuel: Nat
  for +initial: Nat
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for known: {Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context,target) == initial : Nat}
  Plain.RunningTotal(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),
    Nat.add(initial,Source.observed_layer(~C,~Label.measure(~C,~mass,~score),~Merge.relaxed_key,context,
      Source.Pass{depth,allowance,cap,shapes,border,Groups.choices(~Groups.representative,raw)},source)),
    Merge.scan_charged(Merge.layout_limited(depth,allowance),raw,shapes,cap,border,source,fuel,Merge.More{target}))

def run(+cap: Nat,+depth: Nat,+allowance: Nat,+border: Frontier.Border,stage: Upper.Stage,source: Merge.Layer,fuel: Nat) -> Merge.Metered:
  Upper.Stage{raw,shapes} = stage
  +plan = Merge.layout_limited(depth,allowance)
  Merge.scan_charged(plan,raw,shapes,cap,border,source,fuel,Merge.More{Merge.fresh(plan)})

def StageCount(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),
  +context: C,+cap: Nat,+depth: Nat,+allowance: Nat,+border: Frontier.Border,+stage: Upper.Stage,source: Merge.Layer,+fuel: Nat) -> Data:
  Plain.RunningTotal(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),
    Whole.layer_before(~C,~mass,~score,~Merge.relaxed_key,~Groups.representative,Whole.Column{context,cap,stage},source),
    run(cap,depth,allowance,border,stage,source,fuel))

# Guarantees: a completed intermediate charged stage computes the whole-source continuation recurrence from a ready layer.
# Why it matters: every completed stage has the same mathematical count as the plain relaxed scheduler.
law codec_roof_charged_completed_stage:
  for ~C: Data
  for ~mass: Digits.Number -> Nat
  for ~score: Label.Score(~C)
  for ~scales: Reference.ExactScale(~mass)
  for ~merge_add: Observe.JoinAdds(~C,~Weights.add,~Label.measure(~C,~mass,~score))
  for +context: C
  for +cap: Nat
  for +depth: Nat
  for +allowance: Nat
  for +border: Frontier.Border
  for +stage: Upper.Stage
  for source: Merge.Layer
  for +fuel: Nat
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for ready: Ready.Ready(depth,source)
  StageCount(~C,~mass,~score,context,cap,depth,allowance,border,stage,source,fuel)

# Guarantees: the charged scan preserves the destination's array shape, span bounds and open padding when it returns a layer.
# Why it matters: a completed charged stage supplies the ready-source premise for the following stage.
law codec_roof_charged_scan_ready:
  for source: Merge.Layer
  for +raw: +List<Upper.Byte>
  for +depth: Nat
  for +allowance: Nat
  for +shapes: +List<Game.Shape>
  for +cap: Nat
  for +border: Frontier.Border
  for +fuel: Nat
  for target: Merge.Target
  for depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  for checked: Ready.TargetReady(depth,target)
  Ready.ReadyMeter(depth,Merge.scan_charged(Merge.layout_limited(depth,allowance),raw,shapes,cap,border,source,fuel,target))
