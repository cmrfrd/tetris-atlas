import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofSpanInsert.bend as InsertProof
import ./CodecRoofSpanInsertLaws.bend as Insert
import ./CodecRoofSpanWrite.bend as SpanWrite
import ./CodecRoofLayoutLaws.bend as Layout
import ./CodecArrayUpdate.bend as U
import ./CodecArrayUpdateLaws.bend as Update
import ./CodecRoofInsertEffectLaws.bend as Laws

def after_save(~join: Merge.CoefficientJoin(),
  fits: Bool,-table: Array<Merge.Slot>,+depth: Nat,+at: U32,+sizes: Merge.Sizes,+span: Merge.Span,
  +key: Merge.Key,+weights: +List<Weights.Bin>,+prior: Merge.Slot,
  inside: Insert.Fits(depth,at),seen: Laws.ReadAt(table,at,prior),yes: {Laws.may_write(key,prior) == True{} : Bool}) ->
  Laws.Effect(~join,table,depth,key,weights,Merge.save(fits,at,table,sizes,span,Laws.new_slot(~join,key,weights,prior))):
  match fits:
    case False{}: Unit{}
    case True{}: (at,(prior,(inside,seen,yes,{==})))

def place_trace(~join: Merge.CoefficientJoin(),-table: Array<Merge.Slot>,+depth: Nat,+at: U32,+span: Merge.Span,
  +used: Nat,+bins: Nat,+limit: Nat,+bin_limit: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,
  inside: Insert.Fits(depth,at),seen: Laws.ReadAt(table,at,Merge.Open{})) ->
  Laws.Effect(~join,table,depth,key,weights,Merge.place(table,at,used,bins,limit,bin_limit,key,weights,span)):
  +size = List.length(&2,Weights.Bin,weights)
  +total = Nat.add(bins,size)
  after_save(~join,Bool.and(Nat.is_lt(used,limit),Nat.is_le(total,bin_limit)),table,depth,at,Merge.Size{1n+used,total},
    Merge.include_slot(U32.to_nat(at),span),key,weights,Merge.Open{},inside,seen,{==})

def compare_trace(~join: Merge.CoefficientJoin(),+same: Bool,-next: Merge.Layer -> Maybe<&1,Merge.Layer>,-table: Array<Merge.Slot>,
  +depth: Nat,+at: U32,+span: Merge.Span,+used: Nat,+bins: Nat,+bin_limit: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,
  +old: Merge.Key,+previous: +List<Weights.Bin>,+prior_size: Nat,inside: Insert.Fits(depth,at),
  seen: Laws.ReadAt(table,at,Merge.Used{old,previous,prior_size}),
  test: {Merge.same(key,old) == same : Bool},
  collision: Laws.Effect(~join,table,depth,key,weights,next(Merge.Layer{table,Merge.Size{used,bins},span}))) ->
  Laws.Effect(~join,table,depth,key,weights,Merge.try_equal(~join,same,at,table,Merge.Size{used,bins},bin_limit,previous,prior_size,key,weights,span,next)):
  match same:
    case False{}: collision
    case True{}:
      +joined = join(previous,weights)
      +total = Nat.add(Nat.sub(bins,prior_size),List.length(&2,Weights.Bin,joined))
      after_save(~join,Nat.is_le(total,bin_limit),table,depth,at,Merge.Size{used,total},span,key,weights,Merge.Used{old,previous,prior_size},inside,seen,test)

def selected(~join: Merge.CoefficientJoin(),-next: Merge.Layer -> Maybe<&1,Merge.Layer>,-table: Array<Merge.Slot>,
  +depth: Nat,+at: U32,+span: Merge.Span,+sizes: Merge.Sizes,+limit: Nat,+bin_limit: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,
  +prior: Merge.Slot,inside: Insert.Fits(depth,at),seen: Laws.ReadAt(table,at,prior),
  collision: Laws.Effect(~join,table,depth,key,weights,next(Merge.Layer{table,sizes,span}))) ->
  Laws.Effect(~join,table,depth,key,weights,Merge.insert_at(~join,at,limit,bin_limit,key,weights,sizes,(table,prior),span,next)):
  match sizes prior:
    case Merge.Size{+used,+bins} Merge.Open{}:
      place_trace(~join,table,depth,at,span,used,bins,limit,bin_limit,key,weights,inside,seen)
    case Merge.Size{+used,+bins} Merge.Used{+old,+previous,+prior_size}:
      compare_trace(~join,Merge.same(key,old),next,table,depth,at,span,used,bins,bin_limit,key,weights,old,previous,prior_size,inside,seen,{==},collision)

def at_probe(~join: Merge.CoefficientJoin(),-next: Merge.Layer -> Maybe<&1,Merge.Layer>,+tree: U.Tree<Merge.Slot>,
  +depth: Nat,+at: U32,+span: Merge.Span,+sizes: Merge.Sizes,+limit: Nat,+bin_limit: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,
  inside: Insert.Fits(depth,at),
  found: U.ReadAt(Merge.Slot,U.build(Merge.Slot,tree),Update.extent(Merge.Slot,U.build(Merge.Slot,tree)),at),
  collision: Laws.Effect(~join,U.build(Merge.Slot,tree),depth,key,weights,next(Merge.Layer{U.build(Merge.Slot,tree),sizes,span}))) ->
  Laws.Effect(~join,U.build(Merge.Slot,tree),depth,key,weights,Merge.insert_at(~join,at,limit,bin_limit,key,weights,sizes,Array.get(Merge.Slot,U.build(Merge.Slot,tree),at),span,next)):
  (+prior,(+seen,_)) = found
  %Equal.sym(Array<Merge.Slot> & Merge.Slot,Array.get(Merge.Slot,U.build(Merge.Slot,tree),at),(U.build(Merge.Slot,tree),prior),seen) :
    Laws.Effect(~join,U.build(Merge.Slot,tree),depth,key,weights,Merge.insert_at(~join,at,limit,bin_limit,key,weights,sizes,_,span,next))
  selected(~join,next,U.build(Merge.Slot,tree),depth,at,span,sizes,limit,bin_limit,key,weights,prior,inside,seen,collision)

def tree_trace(~join: Merge.CoefficientJoin(),left: Nat,+depth: Nat,+bin_limit: Nat,+at: U32,+tree: U.Tree<Merge.Slot>,
  +sizes: Merge.Sizes,+span: Merge.Span,+key: Merge.Key,+weights: +List<Weights.Bin>,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},inside: Insert.Fits(depth,at)) ->
  Laws.Effect(~join,U.build(Merge.Slot,tree),depth,key,weights,
    Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bin_limit),key,weights,Merge.Layer{U.build(Merge.Slot,tree),sizes,span})):
  match left:
    case 0n: Unit{}
    case 1n++k:
      +plan = Merge.layout_limited(depth,bin_limit)
      +following = Merge.next_slot(plan,at)
      at_probe(~join,more => Merge.insert_with(~join,k,following,plan,key,weights,more),tree,
        depth,at,span,sizes,InsertProof.insert_limit(plan),bin_limit,key,weights,inside,
        U.native_read_at_known_size(Merge.Slot,U.build(Merge.Slot,tree),Update.extent(Merge.Slot,U.build(Merge.Slot,tree)),at,
          U.size_matches(Merge.Slot,U.build(Merge.Slot,tree))),
        tree_trace(~join,k,depth,bin_limit,following,tree,sizes,span,key,weights,scope,
          SpanWrite.natural_bound(depth,bin_limit,following,scope,Layout.codec_roof_merge_next_in_range(depth,bin_limit,at,scope))))

def after_snapshot(~join: Merge.CoefficientJoin(),left: Nat,+depth: Nat,+bin_limit: Nat,+at: U32,-table: Array<Merge.Slot>,
  +sizes: Merge.Sizes,+span: Merge.Span,+key: Merge.Key,+weights: +List<Weights.Bin>,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},inside: Insert.Fits(depth,at),saved: U.Snapshot(Merge.Slot,table)) ->
  Laws.Effect(~join,table,depth,key,weights,
    Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bin_limit),key,weights,Merge.Layer{table,sizes,span})):
  (+tree,+same) = saved
  %same : Laws.Effect(~join,_,depth,key,weights,
    Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bin_limit),key,weights,Merge.Layer{_,sizes,span}))
  tree_trace(~join,left,depth,bin_limit,at,tree,sizes,span,key,weights,scope,inside)

def Laws.codec_roof_insert_effect(join, left, depth, bin_limit, at, table, sizes, span, key, weights, scope, inside):
  after_snapshot(~join,left,depth,bin_limit,at,table,sizes,span,key,weights,scope,inside,U.snapshot(Merge.Slot,table))
