import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofSpan.bend as SP
import ./CodecRoofSpanLaws.bend as Span
import ./CodecRoofLayout.bend as LayoutProof
import ./CodecRoofLayoutLaws.bend as Layout
import ./CodecArrayAddressLaws.bend as Addr
import ./CodecArrayAddress.bend as AP
import ./CodecArrayUpdateLaws.bend as Update
import ./CodecArrayUpdate.bend as U
import ./Bits.bend as Bits
import ./Arithmetic.bend as A
import ./Equality.bend as Equality
import ./Policy.bend as Policy

import ./CodecRoofSpanWriteLaws.bend as Laws

def refute_positive(+test: Bool, no: {test == True{} : Bool} -> Empty) -> {test == False{} : Bool}:
  match test:
    case False{}: {==}
    case True{}: Empty.absurd({True{} == False{} : Bool},no({==}))

def distinct_at_width(-T: Data,+tree: U.Tree<T>,+depth: Nat,+write: U32,+read: U32,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},
  write_ok: {Nat.is_lt(U32.to_nat(write),Bits.word_range(depth)) == True{} : Bool},
  read_ok: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  different: {U32.to_nat(write) == U32.to_nat(read) : Nat} -> Empty,
  shape: Addr.AtDepth(T,depth,U.build(T,tree))) ->
  {Update.matches(T,U.build(T,tree),Addr.width(depth),write,read) == False{} : Bool}:
  refute_positive(Update.matches(T,U.build(T,tree),Addr.width(depth),write,read),
    same => different(Addr.codec_array_same_leaf_indices(T,depth,U.build(T,tree),write,read,scope,write_ok,read_ok,shape,same)))

def value(-T: Data, pair: Array<T> & T) -> T:
  (_, item) = pair
  item

def read_value(-T: Data,-table: Array<T>,+at: U32,+left: T,+right: T,
  before: {Array.get(T,table,at) == (table,left) : Array<T> & T},
  known: {Array.get(T,table,at) == (table,right) : Array<T> & T}) -> {left == right : T}:
  Equal.cong(Array<T> & T,T,value(T),(table,left),(table,right),
    Equal.trans(Array<T> & T,(table,left),Array.get(T,table,at),(table,right),
      Equal.sym(Array<T> & T,Array.get(T,table,at),(table,left),before),known))

def set_preserves(~T: Data, -table: Array<T>,+write: U32,+read: U32,+value: T,+old: T,
  other: {Update.matches(T,table,Update.extent(T,table),write,read) == False{} : Bool},
  known: {Array.get(T,table,read) == (table,old) : Array<T> & T},
  actual: Update.SetEffect(~T,table,write,read,value)) ->
  {Array.get(T,Array.set(T,table,write,value),read) == (Array.set(T,table,write,value),old) : Array<T> & T}:
  (+former,(before,after,_)) = actual
  -target = Array.set(T,table,write,value)
  -hits = Update.matches(T,table,Update.extent(T,table),write,read)
  Equal.trans(Array<T> & T,Array.get(T,target,read),(target,Bool.pick(T,hits,value,former)),(target,old),after,
    Equal.trans(Array<T> & T,(target,Bool.pick(T,hits,value,former)),(target,former),(target,old),
      Equal.cong(Bool,Array<T> & T,found => (target,Bool.pick(T,found,value,former)),hits,False{},other),
      Equal.cong(T,Array<T> & T,v => (target,v),former,old,read_value(T,table,read,former,old,before,known))))

def from_included(+span: Merge.Span,+at: Nat,+yes: {Laws.included(span,at) == True{} : Bool}) -> Span.Contains(span,at):
  match span:
    case Merge.NoneUsed{}: A.false_true(yes)
    case Merge.Covered{first,last}:
      +left = Nat.is_le(first,at)
      +right = Nat.is_le(at,last)
      (Equality.and_left(left,right,yes),Equality.and_right(left,right,yes))

def to_included(+span: Merge.Span,+at: Nat,cover: Span.Contains(span,at)) -> {Laws.included(span,at) == True{} : Bool}:
  match span:
    case Merge.NoneUsed{}: Empty.absurd({False{} == True{} : Bool},cover)
    case Merge.Covered{first,last}:
      (left,right) = cover
      Policy.and_intro(Nat.is_le(first,at),Nat.is_le(at,last),left,right)

def excluded_conflict(+span: Merge.Span,+read: U32,no: Laws.Outside(span,read),cover: Span.Contains(span,U32.to_nat(read))) -> Empty:
  +tested = Laws.included(span,U32.to_nat(read))
  A.false_true(Equal.trans(Bool,False{},tested,True{},Equal.sym(Bool,tested,False{},no),to_included(span,U32.to_nat(read),cover)))

def different_if_covered(+span: Merge.Span,+write: U32,+read: U32,
  covered: Span.Contains(span,U32.to_nat(write)),
  outside: Laws.Outside(span,read),
  equal: {U32.to_nat(write) == U32.to_nat(read) : Nat}) -> Empty:
  +old_at = U32.to_nat(write)
  +new_at = U32.to_nat(read)
  +read_hit = Laws.included(span,new_at)
  A.false_true(Equal.trans(Bool,False{},read_hit,True{},
    Equal.sym(Bool,read_hit,False{},outside),
    Equal.trans(Bool,read_hit,Laws.included(span,old_at),True{},
      Equal.cong(Nat,Bool,n => Laws.included(span,n),new_at,old_at,Equal.sym(Nat,old_at,new_at,equal)),to_included(span,old_at,covered))))

def outside_write(+tree: U.Tree<Merge.Slot>,+depth: Nat,+write: U32,+read: U32,+entry: Merge.Slot,+old: Merge.Span,+new: Merge.Span,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},
  write_ok: {Nat.is_lt(U32.to_nat(write),Bits.word_range(depth)) == True{} : Bool},
  read_ok: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  width_ok: {Update.extent(Merge.Slot,U.build(Merge.Slot,tree)) == Addr.width(depth) : U32},
  shape: Addr.AtDepth(Merge.Slot,depth,U.build(Merge.Slot,tree)),
  covered: Span.Contains(new,U32.to_nat(write)),
  widening: Span.Contains(old,U32.to_nat(read)) -> Span.Contains(new,U32.to_nat(read)),
  previous: Laws.Outside(old,read) -> Laws.OpenAt(U.build(Merge.Slot,tree),read),
  +excluded: Laws.Outside(new,read),
  actual: Update.SetEffect(~Merge.Slot,U.build(Merge.Slot,tree),write,read,entry)) ->
  Laws.OpenAt(Array.set(Merge.Slot,U.build(Merge.Slot,tree),write,entry),read):
  +width = Addr.width(depth)
  +found = Update.extent(Merge.Slot,U.build(Merge.Slot,tree))
  +actual_hit = Update.matches(Merge.Slot,U.build(Merge.Slot,tree),found,write,read)
  +model_hit = Update.matches(Merge.Slot,U.build(Merge.Slot,tree),width,write,read)
  +other = Equal.trans(Bool,actual_hit,model_hit,False{},
    Equal.cong(U32,Bool,n => Update.matches(Merge.Slot,U.build(Merge.Slot,tree),n,write,read),found,width,width_ok),
    distinct_at_width(Merge.Slot,tree,depth,write,read,depth_ok,write_ok,read_ok,
      equal => different_if_covered(new,write,read,covered,excluded,equal),shape))
  set_preserves(~Merge.Slot,U.build(Merge.Slot,tree),write,read,entry,Merge.Open{},other,
    previous(refute_positive(Laws.included(old,U32.to_nat(read)), yes =>
      excluded_conflict(new,read,excluded,widening(from_included(old,U32.to_nat(read),yes))))),actual)

def previous_on_tree(-table: Array<Merge.Slot>,+tree: U.Tree<Merge.Slot>,+old: Merge.Span,+read: U32,
  same: {U.build(Merge.Slot,tree) == table : Array<Merge.Slot>},
  open_before: Laws.Outside(old,read) -> Laws.OpenAt(table,read),
  excluded: Laws.Outside(old,read)) -> Laws.OpenAt(U.build(Merge.Slot,tree),read):
  %Equal.sym(Array<Merge.Slot>,U.build(Merge.Slot,tree),table,same) : Laws.OpenAt(_,read)
  open_before(excluded)

def width_on_tree(-table: Array<Merge.Slot>,+tree: U.Tree<Merge.Slot>,+depth: Nat,
  same: {U.build(Merge.Slot,tree) == table : Array<Merge.Slot>},
  extent: {Update.extent(Merge.Slot,table) == Addr.width(depth) : U32}) ->
  {Update.extent(Merge.Slot,U.build(Merge.Slot,tree)) == Addr.width(depth) : U32}:
  %Equal.sym(Array<Merge.Slot>,U.build(Merge.Slot,tree),table,same) : {Update.extent(Merge.Slot,_) == Addr.width(depth) : U32}
  extent

def outside_saved(-table: Array<Merge.Slot>,+depth: Nat,+write: U32,+read: U32,+entry: Merge.Slot,+old: Merge.Span,+new: Merge.Span,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},
  write_ok: {Nat.is_lt(U32.to_nat(write),Bits.word_range(depth)) == True{} : Bool},
  read_ok: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  width_ok: {Update.extent(Merge.Slot,table) == Addr.width(depth) : U32},
  shape: Addr.AtDepth(Merge.Slot,depth,table),
  covered: Span.Contains(new,U32.to_nat(write)),
  widening: Span.Contains(old,U32.to_nat(read)) -> Span.Contains(new,U32.to_nat(read)),
  previous: Laws.Outside(old,read) -> Laws.OpenAt(table,read),
  excluded: Laws.Outside(new,read),
  snapshot: U.Snapshot(Merge.Slot,table)) ->
  Laws.OpenAt(Array.set(Merge.Slot,table,write,entry),read):
  (+tree,+same) = snapshot
  %same : Laws.OpenAt(Array.set(Merge.Slot,_,write,entry),read)
  outside_write(tree,depth,write,read,entry,old,new,depth_ok,write_ok,read_ok,
    width_on_tree(table,tree,depth,same,width_ok),AP.transport_depth(Merge.Slot,depth,U.build(Merge.Slot,tree),table,same,shape),
    covered,widening,previous_on_tree(table,tree,old,read,same,previous),excluded,
    Update.codec_array_set_read_exact(~Merge.Slot,U.build(Merge.Slot,tree),write,read,entry))

def save_open(fits: Bool,+write: U32,+read: U32,-table: Array<Merge.Slot>,sizes: Merge.Sizes,+span: Merge.Span,+entry: Merge.Slot,
  proof: Laws.Outside(span,read) -> Laws.OpenAt(Array.set(Merge.Slot,table,write,entry),read)) ->
  Laws.OpenOnSuccess(read,Merge.save(fits,write,table,sizes,span,entry)):
  match fits:
    case False{}: Unit{}
    case True{}: proof

def place_saved(-table: Array<Merge.Slot>,+depth: Nat,+write: U32,+read: U32,+entry: Merge.Slot,+span: Merge.Span,+last: Nat,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},
  write_ok: {Nat.is_lt(U32.to_nat(write),Bits.word_range(depth)) == True{} : Bool},
  read_ok: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  width_ok: {Update.extent(Merge.Slot,table) == Addr.width(depth) : U32},
  shape: Addr.AtDepth(Merge.Slot,depth,table),
  previous: Laws.Outside(span,read) -> Laws.OpenAt(table,read),
  snap: U.Snapshot(Merge.Slot,table),
  bounds: Span.Contains(Merge.include_slot(U32.to_nat(write),span),U32.to_nat(write)) &
    Span.Within(Merge.include_slot(U32.to_nat(write),span),last) &
    (@+index: Nat -> Span.Contains(span,index) -> Span.Contains(Merge.include_slot(U32.to_nat(write),span),index))) ->
  @outside: Laws.Outside(Merge.include_slot(U32.to_nat(write),span),read) -> Laws.OpenAt(Array.set(Merge.Slot,table,write,entry),read):
  (written,_,retained) = bounds
  outside => outside_saved(table,depth,write,read,entry,span,Merge.include_slot(U32.to_nat(write),span),depth_ok,write_ok,read_ok,
    width_ok,shape,written,retained(U32.to_nat(read)),previous,outside,snap)

def Laws.codec_roof_span_place_open(table,depth,write,read,used,bins,limit,bin_limit,key,weights,span,last,depth_ok,write_ok,read_ok,last_ok,within,width_ok,shape,previous):
  +size = List.length(&2,Weights.Bin,weights)
  +total = Nat.add(bins,size)
  +entry : Merge.Slot = Merge.Used{key,weights,size}
  save_open(Bool.and(Nat.is_lt(used,limit),Nat.is_le(total,bin_limit)),write,read,table,Merge.Size{1n+used,total},
    Merge.include_slot(U32.to_nat(write),span),entry,
    place_saved(table,depth,write,read,entry,span,last,depth_ok,write_ok,read_ok,width_ok,shape,previous,U.snapshot(Merge.Slot,table),
      Span.codec_roof_span_write_bounds(U32.to_nat(write),span,last,last_ok,within)))

def Laws.codec_roof_span_replace_open(table,depth,write,read,used,bins,bin_limit,key,weights,span,depth_ok,write_ok,read_ok,within,width_ok,shape,previous):
  +size = List.length(&2,Weights.Bin,weights)
  +total = Nat.add(bins,size)
  +entry : Merge.Slot = Merge.Used{key,weights,size}
  save_open(Nat.is_le(total,bin_limit),write,read,table,Merge.Size{used,total},span,entry,
    outside => outside_saved(table,depth,write,read,entry,span,span,depth_ok,write_ok,read_ok,
      width_ok,shape,within,proof => proof,previous,outside,U.snapshot(Merge.Slot,table)))

def head(-table: Array<Merge.Slot>,+read: U32,pair: Span.OpenReads(table,read,1n)) -> Laws.OpenAt(table,read):
  (proof,_) = pair
  proof

def Laws.codec_roof_span_fresh_open(layout,read):
  head(Span.table(Merge.fresh(layout)),read,Span.codec_roof_span_fresh_reads(layout,1n,read))

def natural_bound(+depth: Nat,+bins: Nat,+at: U32,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},
  within: Layout.InRange(Merge.layout_limited(depth,bins),at)) ->
  {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool}:
  +index = U32.to_nat(at)
  +slots = Layout.slots(Merge.layout_limited(depth,bins))
  +limit = Bits.word_range(depth)
  +exact = Layout.codec_roof_merge_layout_width(depth,bins,depth_ok)
  Equal.trans(Bool,Nat.is_lt(index,limit),Nat.is_lt(index,slots),True{},
    Equal.cong(Nat,Bool,n => Nat.is_lt(index,n),limit,slots,Equal.sym(Nat,slots,limit,exact)),
    within)

def Laws.codec_roof_span_seed_open(depth,bins,read,key,depth_ok,read_ok):
  +layout = Merge.layout_limited(depth,bins)
  +write = Merge.seed_slot(layout,key)
  +index = U32.to_nat(write)
  +span : Merge.Span = Merge.Covered{index,index}
  +same = A.le_refl(index)
  +entry : Merge.Slot = Merge.Used{key,Weights.seed(),1n}
  outside => outside_saved(Array.new(Merge.Slot,depth,Merge.Open{}),depth,write,read,entry,Merge.NoneUsed{},span,
    depth_ok,natural_bound(depth,bins,write,depth_ok,Layout.codec_roof_merge_seed_in_range(depth,bins,key,depth_ok)),
    natural_bound(depth,bins,read,depth_ok,read_ok),
    Addr.codec_array_depth_width(Merge.Slot,depth,Array.new(Merge.Slot,depth,Merge.Open{}),
      Addr.codec_array_allocate_depth(Merge.Slot,depth,Merge.Open{})),
    Addr.codec_array_allocate_depth(Merge.Slot,depth,Merge.Open{}),
    (same,same),impossible => Empty.absurd(Span.Contains(span,U32.to_nat(read)),impossible),
    _ => Laws.codec_roof_span_fresh_open(layout,read),outside,U.snapshot(Merge.Slot,Array.new(Merge.Slot,depth,Merge.Open{})))

def used(slot: Merge.Slot) -> Bool:
  match slot:
    case Merge.Used{_,_,_}: True{}
    case Merge.Open{}: False{}

def observed_covered(+inside: Bool,-table: Array<Merge.Slot>,+span: Merge.Span,+at: U32,+key: Merge.Key,+weights: +List<Weights.Bin>,+size: Nat,
  observed: {Array.get(Merge.Slot,table,at) == (table,Merge.Used{key,weights,size}) : Array<Merge.Slot> & Merge.Slot},
  previous: Laws.Outside(span,at) -> Laws.OpenAt(table,at),
  exact: {Laws.included(span,U32.to_nat(at)) == inside : Bool}) -> Span.Contains(span,U32.to_nat(at)):
  match inside:
    case True{}: from_included(span,U32.to_nat(at),exact)
    case False{}:
      +entry : Merge.Slot = Merge.Used{key,weights,size}
      Empty.absurd(Span.Contains(span,U32.to_nat(at)),
        A.false_true(Equal.cong(Merge.Slot,Bool,used,Merge.Open{},entry,
          read_value(Merge.Slot,table,at,Merge.Open{},entry,previous(exact),observed))))

def Laws.codec_roof_span_used_covered(table,span,at,key,weights,size,observed,previous):
  observed_covered(Laws.included(span,U32.to_nat(at)),table,span,at,key,weights,size,observed,previous,{==})
