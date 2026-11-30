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

# 142. Exact intermediate counts from the native source span

type Pass is Data:
  Pass{depth: Nat, allowance: Nat, cap: Nat,
    shapes: +List<Game.Shape>, border: Frontier.Border, options: +List<Groups.Choice>}

def step(pass: Pass) -> Merge.ScanStep:
  Pass{depth,allowance,cap,shapes,border,_} = pass
  Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border}

def options(pass: Pass) -> +List<Groups.Choice>:
  Pass{_,_,_,_,_,options} = pass
  options

def depth(pass: Pass) -> Nat:
  Pass{depth,_,_,_,_,_} = pass
  depth

def observed_slot(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,+context: C,+pass: Pass,slot: Merge.Slot) -> Nat:
  match pass slot:
    case _ Merge.Open{}: 0n
    case Pass{_,_,cap,shapes,_,options} Merge.Used{stored,bins,_}:
      Group.observed_groups(~C,~measure,~project,context,cap,Merge.cursor(stored),shapes,options,bins)

def observed_walk(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,+context: C,+pass: Pass,
  left: Nat,+at: U32,take: Array<Merge.Slot> & Merge.Slot) -> Nat:
  match left take:
    case 0n Tuple{_,slot}: observed_slot(~C,~measure,~project,context,pass,slot)
    case 1n+k Tuple{array,slot}:
      +next = U32.add(at,1)
      Nat.add(observed_slot(~C,~measure,~project,context,pass,slot),observed_walk(~C,~measure,~project,context,pass,k,next,Array.get(Merge.Slot,array,next)))

def observed_span(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,+context: C,+pass: Pass,
  span: Merge.Span,array: Array<Merge.Slot>) -> Nat:
  match span:
    case Merge.NoneUsed{}: 0n
    case Merge.Covered{+first,last}:
      +at = U32.from_nat(first)
      observed_walk(~C,~measure,~project,context,pass,Nat.sub(last,first),at,Array.get(Merge.Slot,array,at))

def observed_layer(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +context: C,+pass: Pass,source: Merge.Layer) -> Nat:
  Merge.Layer{table,_,bounds} = source
  observed_span(~C,~measure,~project,context,pass,bounds,table)

def layer_amount(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +wanted: Merge.Key,+holes: Nat,+odd: Bool,+pass: Pass,source: Merge.Layer) -> Nat:
  observed_layer(~Label.Label,~Label.selected(~mass),~project,Label.Label{wanted,holes,odd},pass,source)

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
    Nat.add(initial,observed_layer(~C,~measure,~project,context,
      Pass{depth,allowance,cap,shapes,border,Groups.choices(~Groups.representative,raw)},source)),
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
    Nat.add(initial,layer_amount(~mass,~project,wanted,holes,odd,
      Pass{depth,allowance,cap,shapes,border,Groups.choices(~Groups.representative,raw)},source)),
    Merge.scan_layer(~(a => b => Weights.merge_with(~each,a,b,base)),~project,Merge.layout_limited(depth,allowance),
      raw,shapes,cap,border,source,fuel,Merge.More{target}))
