import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecPacked.bend as Pack
import ../Tetris/Game.bend as Game
import ./CodecRoofEmitLaws.bend as Emit
import ./Arithmetic.bend as A
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofEmitBounds.bend as BoundProof
import ./CodecRoofEmitBoundsLaws.bend as Bounds
import ./CodecRoofSpanInsertLaws.bend as Insert
import ./CodecRoofSpanWrite.bend as Write
import ./CodecRoofLayoutLaws.bend as Layout
import ./CodecArrayUpdate.bend as U
import ./CodecArrayAll.bend as Slots
import ./CodecRoofInsertEffect.bend as Edit
import ./CodecRoofInsertEffectLaws.bend as EditLaws
import ./CodecArrayAllLaws.bend as SlotLaws
import ./CodecRoofLayerSupportLaws.bend as Laws

def new_bound(~join: Merge.CoefficientJoin(),+limit: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,+prior: Merge.Slot,
  before: Laws.slot_support(limit,prior), added: Bounds.HolesAtMost(limit,weights), keep: Laws.Keep(~join)) ->
  Laws.slot_support(limit,EditLaws.new_slot(~join,key,weights,prior)):
  match prior:
    case Merge.Open{}: added
    case Merge.Used{_,+old,_}: keep(limit,old,weights,before,added)

def apply_write(~join: Merge.CoefficientJoin(),+limit: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,+tree: U.Tree<Merge.Slot>,
  +write: U32,+prior: Merge.Slot,-after: Array<Merge.Slot>,+allowed: Bounds.HolesAtMost(limit,weights),
  +before: SlotLaws.All(~Merge.Slot,~Laws.slot_support,limit,U.build(Merge.Slot,tree)),
  seen: EditLaws.ReadAt(U.build(Merge.Slot,tree),write,prior),
  same: {after == Array.set(Merge.Slot,U.build(Merge.Slot,tree),write,EditLaws.new_slot(~join,key,weights,prior)) : Array<Merge.Slot>},
  keep: Laws.Keep(~join)) -> SlotLaws.All(~Merge.Slot,~Laws.slot_support,limit,after):
  +value = EditLaws.new_slot(~join,key,weights,prior)
  -updated = Array.set(Merge.Slot,U.build(Merge.Slot,tree),write,value)
  Slots.rewrite_table(~Merge.Slot,~Laws.slot_support,limit,updated,after,Equal.sym(Array<Merge.Slot>,after,updated,same),
    SlotLaws.codec_array_all_set(~Merge.Slot,~Laws.slot_support,U.build(Merge.Slot,tree),limit,write,value,before,
      new_bound(~join,limit,key,weights,prior,
        SlotLaws.codec_array_all_read(~Merge.Slot,~Laws.slot_support,U.build(Merge.Slot,tree),limit,write,prior,before,seen),allowed,keep)))

def from_edit(~join: Merge.CoefficientJoin(),+depth: Nat,+limit: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,+tree: U.Tree<Merge.Slot>,
  result: Maybe<&1,Merge.Layer>,
  before: SlotLaws.All(~Merge.Slot,~Laws.slot_support,limit,U.build(Merge.Slot,tree)),
  added: Bounds.HolesAtMost(limit,weights),
  change: EditLaws.Effect(~join,U.build(Merge.Slot,tree),depth,key,weights,result),
  keep: Laws.Keep(~join)) -> Laws.MaybeSupport(limit,result):
  match result:
    case None{}: Unit{}
    case Some{Merge.Layer{after,_,_}}:
      (+at,(+prior,(_,seen,_,same))) = change
      apply_write(~join,limit,key,weights,tree,at,prior,after,added,before,seen,same,keep)

def apply_snapshot(~join: Merge.CoefficientJoin(),+depth: Nat,+allowance: Nat,+limit: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,
  -source: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,+scope: {Nat.is_le(depth,31n) == True{} : Bool},
  before: SlotLaws.All(~Merge.Slot,~Laws.slot_support,limit,source),
  added: Bounds.HolesAtMost(limit,weights),copy: U.Snapshot(Merge.Slot,source),keep: Laws.Keep(~join)) ->
  Laws.MaybeSupport(limit,Merge.offer_with(~join,Merge.layout_limited(depth,allowance),key,weights,Merge.Layer{source,sizes,span})):
  (+tree,+same) = copy
  %same : Laws.MaybeSupport(limit,Merge.offer_with(~join,Merge.layout_limited(depth,allowance),key,weights,Merge.Layer{_,sizes,span}))
  +plan = Merge.layout_limited(depth,allowance)
  +at = Merge.seed_slot(plan,key)
  from_edit(~join,depth,limit,key,weights,tree,Merge.offer_with(~join,plan,key,weights,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
    Slots.rewrite_table(~Merge.Slot,~Laws.slot_support,limit,source,U.build(Merge.Slot,tree),Equal.sym(Array<Merge.Slot>,U.build(Merge.Slot,tree),source,same),before),
    added,EditLaws.codec_roof_insert_effect(~join,128n,depth,allowance,at,U.build(Merge.Slot,tree),sizes,span,key,weights,scope,
      Write.natural_bound(depth,allowance,at,scope,Layout.codec_roof_merge_seed_in_range(depth,allowance,key,scope))),keep)

def offer_support(~join: Merge.CoefficientJoin(),+depth: Nat,+allowance: Nat,+limit: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,
  source: Merge.Layer,scope: {Nat.is_le(depth,31n) == True{} : Bool},before: Laws.LayerSupport(limit,source),
  added: Bounds.HolesAtMost(limit,weights),keep: Laws.Keep(~join)) ->
  Laws.MaybeSupport(limit,Merge.offer_with(~join,Merge.layout_limited(depth,allowance),key,weights,source)):
  Merge.Layer{table,sizes,span} = source
  apply_snapshot(~join,depth,allowance,limit,key,weights,table,sizes,span,scope,before,added,U.snapshot(Merge.Slot,table),keep)

def Laws.codec_roof_fresh_support(plan, limit):
  Merge.Layout{depth,_,_,_,_} = plan
  SlotLaws.codec_array_all_uniform(~Merge.Slot,~Laws.slot_support,depth,limit,Merge.Open{},Unit{})

def Laws.codec_roof_seeded_support(plan, key, limit):
  +depth = Merge.plan_depth(plan)
  +start = Merge.seed_slot(plan,key)
  SlotLaws.codec_array_all_set(~Merge.Slot,~Laws.slot_support,Array.new(Merge.Slot,depth,Merge.Open{}),limit,start,Merge.Used{key,Weights.seed(),1n},
    SlotLaws.codec_array_all_uniform(~Merge.Slot,~Laws.slot_support,depth,limit,Merge.Open{},Unit{}),(A.zero_le(limit),Unit{}))

def weaken_bins(+bins: +List<Weights.Bin>,+limit: Nat,+upper: Nat,
  +bound: {Nat.is_le(limit,upper) == True{} : Bool},prior: Bounds.HolesAtMost(limit,bins)) ->
  Bounds.HolesAtMost(upper,bins):
  match bins:
    case Nil{}: Unit{}
    case Con{Weights.Bin{+holes,_,_},+rest}:
      (head,tail) = prior
      (A.le_trans(holes,limit,upper,head,bound),weaken_bins(rest,limit,upper,bound,tail))

def shift_support(+bins: +List<Weights.Bin>,+limit: Nat,+extra: Nat,+odd: Bool,+cap: Nat,
  small: {Nat.is_le(extra,7n) == True{} : Bool},before: Bounds.HolesAtMost(limit,bins)) ->
  Bounds.HolesAtMost(Nat.add(limit,7n),Weights.shift(bins,extra,odd,cap)):
  weaken_bins(Weights.shift(bins,extra,odd,cap),Nat.add(limit,extra),Nat.add(limit,7n),
    A.add_left(limit,extra,7n,small),Bounds.codec_roof_shift_holes_bounded(bins,limit,extra,odd,cap,before))

def Laws.codec_roof_terminal_support_admitted(bins, limit, extra, odd, cap, small, bound, before):
  Bounds.codec_roof_shift_emit_admitted(bins,limit,extra,odd,cap,
    A.le_trans(Nat.add(limit,extra),Nat.add(limit,7n),70n,A.add_left(limit,extra,7n,small),bound),before)

def placed_supported(+limit: Nat,+fuel: Nat,+sizes: Merge.Sizes,result: Maybe<&1,Merge.Layer>,
  checked: Laws.MaybeSupport(limit,result)) -> Laws.MeteredSupport(limit,Merge.placed(fuel,sizes,result)):
  match result:
    case Some{_}: checked
    case None{}: Unit{}

def shifted_view(~join: Merge.CoefficientJoin(),
  +depth: Nat,+allowance: Nat,+limit: Nat,+fuel: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,
  -table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},before: SlotLaws.All(~Merge.Slot,~Laws.slot_support,limit,table),
  added: Bounds.HolesAtMost(limit,weights),keep: Laws.Keep(~join),view: U.Snapshot(Merge.Slot,table)) ->
  Laws.MeteredSupport(limit,Merge.placed(fuel,sizes,Merge.offer_with(~join,Merge.layout_limited(depth,allowance),key,weights,Merge.Layer{table,sizes,span}))):
  (+tree,+same) = view
  +plan = Merge.layout_limited(depth,allowance)
  %same : Laws.MeteredSupport(limit,Merge.placed(fuel,sizes,Merge.offer_with(~join,plan,key,weights,Merge.Layer{_,sizes,span})))
  placed_supported(limit,fuel,sizes,Merge.offer_with(~join,plan,key,weights,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
    offer_support(~join,depth,allowance,limit,key,weights,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},scope,
      Slots.rewrite_table(~Merge.Slot,~Laws.slot_support,limit,table,U.build(Merge.Slot,tree),Equal.sym(Array<Merge.Slot>,U.build(Merge.Slot,tree),table,same),before),
      added,keep))

def shifted_supported(~join: Merge.CoefficientJoin(),
  +weights: +List<Weights.Bin>,+depth: Nat,+allowance: Nat,+limit: Nat,+fuel: Nat,+key: Merge.Key,
  layer: Merge.Layer,scope: {Nat.is_le(depth,31n) == True{} : Bool},before: Laws.LayerSupport(limit,layer),
  added: Bounds.HolesAtMost(limit,weights),keep: Laws.Keep(~join)) ->
  Laws.MeteredSupport(limit,Merge.offer_shifted(~join,weights,fuel,Merge.layout_limited(depth,allowance),key,layer)):
  match weights layer:
    case Nil{} _: before
    case Con{+head,+tail} Merge.Layer{table,+sizes,+span}:
      shifted_view(~join,depth,allowance,limit,fuel,key,Con{head,tail},table,sizes,span,scope,before,added,keep,U.snapshot(Merge.Slot,table))

def Laws.codec_roof_emit_support(join, target, depth, allowance, limit, shapes, cap, border, key, bins, extra, odd, fuel, scope, small, before, coefficients, keep):
  match target:
    case Merge.More{layer}:
      shifted_supported(~join,Weights.shift(bins,extra,odd,cap),depth,allowance,Nat.add(limit,7n),fuel,key,layer,scope,
        before,shift_support(bins,limit,extra,odd,cap,small,coefficients),keep)
    case Merge.Last{_}: Unit{}

def Laws.codec_roof_native_offer_support(depth, allowance, limit, key, weights, source, scope, before, added):
  offer_support(~Weights.add,depth,allowance,limit,key,weights,source,scope,before,added,
    bound => left => right => left_ok => right_ok => Bounds.codec_roof_native_merge_holes_bounded(left,right,bound,left_ok,right_ok))
