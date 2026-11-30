import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ./CodecRoofGroupMassLaws.bend as Group
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofLayerLaws.bend as Ready
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofWholeSourceLaws.bend as Whole

# 162. The continuation recurrence for a completed native layer

def amount_before(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),~project: Upper.Cursor -> Merge.Key,
  +column: Whole.Column<C>,source: Merge.Layer) -> Nat:
  Observe.layer_amount(~Whole.Column<C>,~Label.measure(~Whole.Column<C>,~mass,~Whole.score_before(~C,~score,~project,~Groups.representative)),column,source)

def run(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~base: Nat,~project: Upper.Cursor -> Merge.Key,
  +cap: Nat,+depth: Nat,+allowance: Nat,+border: Frontier.Border,stage: Upper.Stage,source: Merge.Layer,fuel: Nat) -> Merge.Metered:
  Upper.Stage{raw,shapes} = stage
  +plan = Merge.layout_limited(depth,allowance)
  Merge.scan_layer(~(a => b => Weights.merge_with(~each,a,b,base)),~project,plan,raw,shapes,cap,border,source,fuel,Merge.More{Merge.fresh(plan)})

def Count(~C: Data,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,
  ~mass: Digits.Number -> Nat,~score: Label.Score(~C),~base: Nat,~project: Upper.Cursor -> Merge.Key,
  +context: C,+cap: Nat,+depth: Nat,+allowance: Nat,+border: Frontier.Border,+stage: Upper.Stage,
  source: Merge.Layer,+fuel: Nat) -> Data:
  Group.RunningTotal(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),
    amount_before(~C,~mass,~score,~project,Whole.Column{context,cap,stage},source),
    run(~each,~base,~project,cap,depth,allowance,border,stage,source,fuel))

# Guarantees: a completed native intermediate scan observes the destination under the given score exactly as the source under its pulled-back score.
# Why it matters: the verified recurrence applies without modeling one entry per original upper word.
law codec_roof_completed_stage_score:
  for ~C: Data
  for ~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number
  for ~mass: Digits.Number -> Nat
  for ~score: Label.Score(~C)
  for ~base: Nat
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number ->
    {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for ~project: Upper.Cursor -> Merge.Key
  for +context: C
  for +cap: Nat
  for +depth: Nat
  for +allowance: Nat
  for +border: Frontier.Border
  for +stage: Upper.Stage
  for source: Merge.Layer
  for +fuel: Nat
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +ready: Ready.Ready(depth,source)
  Count(~C,~each,~mass,~score,~base,~project,context,cap,depth,allowance,border,stage,source,fuel)
