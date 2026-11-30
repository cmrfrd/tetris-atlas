import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecPacked.bend as Pack
import ../Tetris/Game.bend as Game
import ./CodecRoofEmitLaws.bend as Emit
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofEmitBoundsLaws.bend as Bounds
import ./CodecArrayAllLaws.bend as SlotLaws

# 131. Hole support through native roof layer updates

def slot_support(+limit: Nat, +slot: Merge.Slot) -> Data:
  match slot:
    case Merge.Open{}: Unit
    case Merge.Used{_,bins,_}: Bounds.HolesAtMost(limit,bins)

def Keep(~join: Merge.CoefficientJoin()) -> Type:
  @+limit: Nat -> @+left: +List<Weights.Bin> -> @+right: +List<Weights.Bin> ->
    Bounds.HolesAtMost(limit,left) -> Bounds.HolesAtMost(limit,right) -> Bounds.HolesAtMost(limit,join(left,right))

def LayerSupport(+limit: Nat,layer: Merge.Layer) -> Data:
  Merge.Layer{table,_,_} = layer
  SlotLaws.All(~Merge.Slot,~slot_support,limit,table)

def MaybeSupport(+limit: Nat,outcome: Maybe<&1,Merge.Layer>) -> Data:
  match outcome:
    case None{}: Unit
    case Some{layer}: LayerSupport(limit,layer)

def TargetSupport(+limit: Nat,target: Merge.Target) -> Data:
  match target:
    case Merge.More{layer}: LayerSupport(limit,layer)
    case Merge.Last{_}: Unit

def MeteredSupport(+limit: Nat,result: Merge.Metered) -> Data:
  match result:
    case Merge.Running{_,target}: TargetSupport(limit,target)
    case _: Unit

# Guarantees: an empty native layer satisfies every hole bound.
# Why it matters: each stage starts with an empty destination.
law codec_roof_fresh_support:
  for plan: Merge.Layout
  for +limit: Nat
  LayerSupport(limit,Merge.fresh(plan))

# Guarantees: the seeded native layer satisfies every hole bound.
# Why it matters: the seed has zero holes before any column is processed.
law codec_roof_seeded_support:
  for +plan: Merge.Layout
  for +key: Merge.Key
  for +limit: Nat
  LayerSupport(limit,Merge.seeded_layer(plan,key))

# Guarantees: a terminal column of at most seven holes gives only in-range histogram addresses when the total bound is at most 70.
# Why it matters: all emitted coefficients can be counted and read at their exact labels.
law codec_roof_terminal_support_admitted:
  for +bins: +List<Weights.Bin>
  for +limit: Nat
  for +extra: Nat
  for +odd: Bool
  for +cap: Nat
  for small: {Nat.is_le(extra,7n) == True{} : Bool}
  for bound: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool}
  for before: Bounds.HolesAtMost(limit,bins)
  Emit.Admitted(Pack.slot_depth(Upper.spectrum_slots(cap)),Weights.shift(bins,extra,odd,cap))

# Guarantees: emission preserves the destination bound on any returned intermediate layer, including a capped spectrum or a failed insertion.
# Why it matters: a column advances the common hole bound by seven without changing the fuel and capacity behavior.
law codec_roof_emit_support:
  for ~join: Merge.CoefficientJoin()
  for target: Merge.Target
  for +depth: Nat
  for +allowance: Nat
  for +limit: Nat
  for +shapes: +List<Game.Shape>
  for +cap: Nat
  for +border: Frontier.Border
  for +key: Merge.Key
  for +bins: +List<Weights.Bin>
  for +extra: Nat
  for +odd: Bool
  for +fuel: Nat
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for small: {Nat.is_le(extra,7n) == True{} : Bool}
  for before: TargetSupport(Nat.add(limit,7n),target)
  for coefficients: Bounds.HolesAtMost(limit,bins)
  for keep: Keep(~join)
  MeteredSupport(Nat.add(limit,7n),Merge.emit(~join,target,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},key,bins,extra,odd,fuel))

# Guarantees: offering bounded coefficients with the production join preserves the layer's hole bound on success.
# Why it matters: the invariant holds through the actual native hash update and exact digit addition.
law codec_roof_native_offer_support:
  for +depth: Nat
  for +allowance: Nat
  for +limit: Nat
  for +key: Merge.Key
  for +weights: +List<Weights.Bin>
  for source: Merge.Layer
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for before: LayerSupport(limit,source)
  for added: Bounds.HolesAtMost(limit,weights)
  MaybeSupport(limit,Merge.offer(Merge.layout_limited(depth,allowance),key,weights,source))
