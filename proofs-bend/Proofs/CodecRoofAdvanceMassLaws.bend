import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./CodecArrayMassLaws.bend as ArrayMass
import ./CodecRoofInsertMassLaws.bend as Mass

# 138. Exact coefficient addition when extending an intermediate roof layer

def layer_mass(~mass: Digits.Number -> Nat,+wanted: Merge.Key,+holes: Nat,+odd: Bool,layer: Merge.Layer) -> Nat:
  Merge.Layer{table,_,_} = layer
  ArrayMass.total(~Merge.Slot,~Mass.contribution(~mass,wanted,holes,odd),table)

def MoreDelta(~mass: Digits.Number -> Nat,+wanted: Merge.Key,+holes: Nat,+odd: Bool,+amount: Nat,
  -before: Merge.Layer, result: Merge.Metered) -> Data:
  match result:
    case Merge.Running{_,Merge.More{after}}:
      {layer_mass(~mass,wanted,holes,odd,after) == Nat.add(layer_mass(~mass,wanted,holes,odd,before),amount) : Nat}
    case Merge.Running{_,Merge.Last{_}}: Empty
    case _: Unit

def shifted_amount(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +wanted: Merge.Key,+holes: Nat,+odd: Bool,+cap: Nat,
  +cursor: Upper.Cursor,+column: U32,+byte: Upper.Byte,bins: +List<Weights.Bin>) -> Nat:
  Upper.Byte{_,cost,cells} = byte
  +key = project(Upper.with_column(cursor,column,byte))
  Mass.increment(~mass,wanted,key,holes,odd,Weights.shift(bins,cost,Nat.is_eq(Nat.mod(cells,2n),1n),cap))

# Guarantees: a running intermediate transfer adds the shifted, capped coefficient at the projected key.
# Why it matters: an accepted original byte has a precise contribution even after grouping or merging.
law codec_roof_advance_adds_mass:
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
  for +column: U32
  for +byte: Upper.Byte
  for +bins: +List<Weights.Bin>
  for layer: Merge.Layer
  for +fuel: Nat
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  MoreDelta(~mass,wanted,holes,odd,shifted_amount(~mass,~project,wanted,holes,odd,cap,cursor,column,byte,bins),layer,
    Merge.advance(~(a => b => Weights.merge_with(~each,a,b,base)),~project,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},
      cursor,column,byte,bins,fuel,Merge.More{layer}))

# Guarantees: a fresh intermediate layer has zero mass at every geometry key and label.
# Why it matters: a new destination counts only the transitions that reach it.
law codec_roof_fresh_mass_zero:
  for ~mass: Digits.Number -> Nat
  for +wanted: Merge.Key
  for +holes: Nat
  for +odd: Bool
  for plan: Merge.Layout
  {layer_mass(~mass,wanted,holes,odd,Merge.fresh(plan)) == 0n : Nat}

# Guarantees: the actual seeded layer contributes exactly the seed spectrum at the initial key.
# Why it matters: the stage count recurrence starts from one empty upper word.
law codec_roof_seed_adds_mass:
  for ~mass: Digits.Number -> Nat
  for +wanted: Merge.Key
  for +seed: Merge.Key
  for +holes: Nat
  for +odd: Bool
  for +plan: Merge.Layout
  {layer_mass(~mass,wanted,holes,odd,Merge.seeded_layer(plan,seed)) ==
    Mass.increment(~mass,wanted,seed,holes,odd,Weights.seed()) : Nat}
