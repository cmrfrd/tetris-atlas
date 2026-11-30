import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/Game.bend as Game
import ./CodecRoofAdvanceMassLaws.bend as Mass
import ./CodecRoofInsertMassLaws.bend as Label
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofGroupMassLaws.bend as Group
import ./CodecRoofSpanObservation.bend as Source

# 142. Exact intermediate counts from the native source span

# Guarantees: a completed grouped scan adds the exact weighted observation of its original byte transfers.
# Why it matters: the fast native layer can be observed by the number of continuations from each key and label.
law codec_roof_grouped_scan_observation:
  for ~C: Data
  for ~join: Merge.CoefficientJoin()
  for ~measure: Observe.Measure(~C)
  for ~merge_add: Observe.JoinAdds(~C,~join,~measure)
  for ~empty: Observe.EmptyZero(~C,~measure)
  for ~project: Upper.Cursor -> Merge.Key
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
  for known: {Observe.layer_amount(~C,~measure,context,target) == initial : Nat}
  Group.RunningTotal(~Observe.layer_amount(~C,~measure,context),
    Nat.add(initial,Source.observed_layer(~C,~measure,~project,context,
      Source.Pass{depth,allowance,cap,shapes,border,Groups.choices(~Groups.representative,raw)},source)),
    Merge.scan_layer(~join,~project,Merge.layout_limited(depth,allowance),raw,shapes,cap,border,source,fuel,Merge.More{target}))

# Guarantees: a completed native intermediate scan adds the exact expected count from the scanned source span.
# Why it matters: the native scan can be composed by layer without tracking individual upper words.
law codec_roof_grouped_scan_mass:
  for ~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number
  for ~mass: Digits.Number -> Nat
  for ~project: Upper.Cursor -> Merge.Key
  for ~base: Nat
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for +wanted: Merge.Key
  for +holes: Nat
  for +odd: Bool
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
  for known: {Mass.layer_mass(~mass,wanted,holes,odd,target) == initial : Nat}
  Group.RunningTotal(~Observe.layer_amount(~Label.Label,~Label.selected(~mass),Label.Label{wanted,holes,odd}),
    Nat.add(initial,Source.layer_amount(~mass,~project,wanted,holes,odd,
      Source.Pass{depth,allowance,cap,shapes,border,Groups.choices(~Groups.representative,raw)},source)),
    Merge.scan_layer(~(a => b => Weights.merge_with(~each,a,b,base)),~project,Merge.layout_limited(depth,allowance),
      raw,shapes,cap,border,source,fuel,Merge.More{target}))
