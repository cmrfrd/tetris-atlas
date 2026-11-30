import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./CodecArrayMassLaws.bend as ArrayMass
import ./CodecRoofSpanInsertLaws.bend as Insert

# 154. Additive observations of the native roof layers

def Measure(~C: Data) -> Type:
  @+context: C -> @+key: Merge.Key -> @+bins: +List<Weights.Bin> -> Nat

def JoinAdds(~C: Data,~join: Merge.CoefficientJoin(),~measure: Measure(~C)) -> Type:
  @+context: C -> @+key: Merge.Key -> @+left: +List<Weights.Bin> -> @+right: +List<Weights.Bin> ->
    {measure(context,key,join(left,right)) == Nat.add(measure(context,key,left),measure(context,key,right)) : Nat}

def EmptyZero(~C: Data,~measure: Measure(~C)) -> Type:
  @+context: C -> @+key: Merge.Key -> {measure(context,key,[]) == 0n : Nat}

def slot_amount(~C: Data,~measure: Measure(~C),+context: C,slot: Merge.Slot) -> Nat:
  match slot:
    case Merge.Open{}: 0n
    case Merge.Used{key,bins,_}: measure(context,key,bins)

def table_amount(~C: Data,~measure: Measure(~C),+context: C,table: Array<Merge.Slot>) -> Nat:
  ArrayMass.total(~Merge.Slot,~slot_amount(~C,~measure,context),table)

def layer_amount(~C: Data,~measure: Measure(~C),+context: C,layer: Merge.Layer) -> Nat:
  Merge.Layer{table,_,_} = layer
  table_amount(~C,~measure,context,table)

def Added(~C: Data,~measure: Measure(~C),+context: C,+amount: Nat,
  -before: Array<Merge.Slot>,result: Maybe<&1,Merge.Layer>) -> Data:
  match result:
    case None{}: Unit
    case Some{Merge.Layer{after,_,_}}:
      {table_amount(~C,~measure,context,after) == Nat.add(table_amount(~C,~measure,context,before),amount) : Nat}

# Guarantees: a successful native hash insertion adds the incoming observation to the table sum.
# Why it matters: a continuation-weighted count survives native collisions, replacement and insertion.
law codec_roof_insert_adds_observation:
  for ~C: Data
  for ~join: Merge.CoefficientJoin()
  for ~measure: Measure(~C)
  for ~merge_add: JoinAdds(~C,~join,~measure)
  for +context: C
  for +key: Merge.Key
  for +depth: Nat
  for +incoming: +List<Weights.Bin>
  for +left: Nat
  for +at: U32
  for +allowance: Nat
  for before: Array<Merge.Slot>
  for +sizes: Merge.Sizes
  for +span: Merge.Span
  for fits: Insert.Fits(depth,at)
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  Added(~C,~measure,context,measure(context,key,incoming),before,
    Merge.insert_with(~join,left,at,Merge.layout_limited(depth,allowance),key,incoming,Merge.Layer{before,sizes,span}))

# Guarantees: a fresh native layer has zero observed mass.
# Why it matters: a new destination starts with no contributions for every continuation.
law codec_roof_fresh_observation_zero:
  for ~C: Data
  for ~measure: Measure(~C)
  for +context: C
  for plan: Merge.Layout
  {layer_amount(~C,~measure,context,Merge.fresh(plan)) == 0n : Nat}

# Guarantees: the seeded layer has exactly one observation at its initial geometry and spectrum.
# Why it matters: a recurrence can begin with the actual allocation and seed write.
law codec_roof_seed_observation_exact:
  for ~C: Data
  for ~measure: Measure(~C)
  for +context: C
  for +seed: Merge.Key
  for +plan: Merge.Layout
  {layer_amount(~C,~measure,context,Merge.seeded_layer(plan,seed)) == measure(context,seed,Weights.seed()) : Nat}

def MoreDelta(~C: Data,~measure: Measure(~C),+context: C,+amount: Nat,-before: Merge.Layer,result: Merge.Metered) -> Data:
  match result:
    case Merge.Running{_,Merge.More{after}}:
      {layer_amount(~C,~measure,context,after) == Nat.add(layer_amount(~C,~measure,context,before),amount) : Nat}
    case Merge.Running{_,Merge.Last{_}}: Empty
    case _: Unit

def shifted_amount(~C: Data,~measure: Measure(~C),~project: Upper.Cursor -> Merge.Key,+context: C,+cap: Nat,
  +cursor: Upper.Cursor,+column: U32,+byte: Upper.Byte,bins: +List<Weights.Bin>) -> Nat:
  Upper.Byte{_,cost,cells} = byte
  +key = project(Upper.with_column(cursor,column,byte))
  measure(context,key,Weights.shift(bins,cost,Nat.is_eq(Nat.mod(cells,2n),1n),cap))

# Guarantees: a running intermediate transfer adds the observation of the actual shifted spectrum at its projected key.
# Why it matters: a dropped over-cap spectrum contributes zero and a successful offer contributes all its weighted histories.
law codec_roof_advance_adds_observation:
  for ~C: Data
  for ~join: Merge.CoefficientJoin()
  for ~measure: Measure(~C)
  for ~merge_add: JoinAdds(~C,~join,~measure)
  for ~empty: EmptyZero(~C,~measure)
  for ~project: Upper.Cursor -> Merge.Key
  for +context: C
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
  MoreDelta(~C,~measure,context,shifted_amount(~C,~measure,~project,context,cap,cursor,column,byte,bins),layer,
    Merge.advance(~join,~project,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},
      cursor,column,byte,bins,fuel,Merge.More{layer}))
