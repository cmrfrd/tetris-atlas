import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./CodecRoofInsertMassLaws.bend as Label
import ./CodecRoofLayerObservationLaws.bend as Observe

# 141. Exact intermediate counts from grouped roof choices

def observed_bytes(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +context: C,+cap: Nat,
  +cursor: Upper.Cursor,+column: U32,bytes: +List<Upper.Byte>,+bins: +List<Weights.Bin>) -> Nat:
  match bytes:
    case Nil{}: 0n
    case Con{head,rest}:
      Nat.add(Observe.shifted_amount(~C,~measure,~project,context,cap,cursor,column,head,bins),
        observed_bytes(~C,~measure,~project,context,cap,cursor,column,rest,bins))

def RunningTotal(~observe: Merge.Layer -> Nat,+total: Nat,state: Merge.Metered) -> Data:
  match state:
    case Merge.Running{_,Merge.More{layer}}: {observe(layer) == total : Nat}
    case Merge.Running{_,Merge.Last{_}}: Empty
    case _: Unit

def observed_choice(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  blocked: Bool,+context: C,+cap: Nat,+cursor: Upper.Cursor,
  +column: U32,raw: +List<Upper.Byte>,+bins: +List<Weights.Bin>) -> Nat:
  match blocked:
    case True{}: 0n
    case False{}: observed_bytes(~C,~measure,~project,context,cap,cursor,column,raw,bins)

def observed_groups(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +context: C,+cap: Nat,+cursor: Upper.Cursor,
  +shapes: +List<Game.Shape>,options: +List<Groups.Choice>,+bins: +List<Weights.Bin>) -> Nat:
  match options:
    case Nil{}: 0n
    case Con{Groups.Choice{+column,_,raw},rest}:
      +blocked = Frontier.possible(Upper.with_window(cursor,column),shapes)
      Nat.add(observed_choice(~C,~measure,~project,blocked,context,cap,cursor,column,raw,bins),
        observed_groups(~C,~measure,~project,context,cap,cursor,shapes,rest,bins))

def choice_amount(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  blocked: Bool,+wanted: Merge.Key,+holes: Nat,+odd: Bool,+cap: Nat,+cursor: Upper.Cursor,
  +column: U32,raw: +List<Upper.Byte>,+bins: +List<Weights.Bin>) -> Nat:
  observed_choice(~Label.Label,~Label.selected(~mass),~project,blocked,Label.Label{wanted,holes,odd},cap,cursor,column,raw,bins)

def groups_amount(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +wanted: Merge.Key,+holes: Nat,+odd: Bool,+cap: Nat,+cursor: Upper.Cursor,
  +shapes: +List<Game.Shape>,options: +List<Groups.Choice>,+bins: +List<Weights.Bin>) -> Nat:
  observed_groups(~Label.Label,~Label.selected(~mass),~project,Label.Label{wanted,holes,odd},cap,cursor,shapes,options,bins)

# Guarantees: a complete grouped expansion adds the exact observation of every admitted original byte.
# Why it matters: many labels and keys can be counted together with the same native fuel and merge loop.
law codec_roof_grouped_choice_observation:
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
  for +cursor: Upper.Cursor
  for +bins: +List<Weights.Bin>
  for +options: +List<Groups.Choice>
  for +initial: Nat
  for run: Merge.Metered
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for known: RunningTotal(~Observe.layer_amount(~C,~measure,context),initial,run)
  RunningTotal(~Observe.layer_amount(~C,~measure,context),
    Nat.add(initial,observed_groups(~C,~measure,~project,context,cap,cursor,shapes,options,bins)),
    Merge.expand(~join,~project,options,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},cursor,bins,run))

# Guarantees: a complete grouped expansion increases each observed layer total by the sum of the admitted original bytes.
# Why it matters: repeated keys and rejected groups are accounted for by the actual native fuel and merge loop.
law codec_roof_grouped_choice_mass:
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
  for +cursor: Upper.Cursor
  for +bins: +List<Weights.Bin>
  for +options: +List<Groups.Choice>
  for +initial: Nat
  for run: Merge.Metered
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for known: RunningTotal(~Observe.layer_amount(~Label.Label,~Label.selected(~mass),Label.Label{wanted,holes,odd}),initial,run)
  RunningTotal(~Observe.layer_amount(~Label.Label,~Label.selected(~mass),Label.Label{wanted,holes,odd}),
    Nat.add(initial,groups_amount(~mass,~project,wanted,holes,odd,cap,cursor,shapes,options,bins)),
    Merge.expand(~(a => b => Weights.merge_with(~each,a,b,base)),~project,
      options,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},cursor,bins,run))
