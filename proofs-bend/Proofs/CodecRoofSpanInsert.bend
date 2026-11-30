import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofSpanWrite.bend as WriteProof
import ./CodecRoofSpanWriteLaws.bend as Write
import ./CodecRoofSpanLaws.bend as Span
import ./CodecRoofLayoutLaws.bend as Layout
import ./CodecArrayAddress.bend as AP
import ./CodecArrayAddressLaws.bend as Addr
import ./CodecArrayUpdate.bend as U
import ./CodecArrayUpdateLaws.bend as Update
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecRoofSpan.bend as SpanProof
import ./CodecRoofLayout.bend as LayoutProof
import ./CodecRoofSpanInsertLaws.bend as Laws

def at_offset(+index: Nat,+count: Nat,-table: Array<Merge.Slot>,+span: Merge.Span,+at: U32,
  fits: {Nat.is_le(1n+index,count) == True{} : Bool}, evidence: Laws.Invariant(table,span,at,count)) ->
  Laws.Skipped(table,Span.advance(index,at),Write.included(span,U32.to_nat(Span.advance(index,at)))):
  match index count:
    case _ 0n:
      +read = Span.advance(index,at)
      Empty.absurd(Laws.Skipped(table,read,Write.included(span,U32.to_nat(read))),A.false_true(fits))
    case 0n 1n+k:
      (here,_) = evidence
      here
    case 1n++offset 1n++k:
      (_,tail) = evidence
      at_offset(offset,k,table,span,U32.add(at,1),fits,tail)

def outside_read(-table: Array<Merge.Slot>,+span: Merge.Span,+at: U32,
  no: Write.Outside(span,at),
  seen: Laws.Skipped(table,at,Write.included(span,U32.to_nat(at)))) -> Write.OpenAt(table,at):
  %no : Laws.Skipped(table,at,_)
  seen

def fresh_certificate(-table: Array<Merge.Slot>,count: Nat,+at: U32,
  reads: Span.OpenReads(table,at,count)) -> Laws.Invariant(table,Merge.NoneUsed{},at,count):
  match count:
    case 0n: Unit{}
    case 1n++k:
      (first,tail) = reads
      (first,fresh_certificate(table,k,U32.add(at,1),tail))

def Laws.codec_roof_span_fresh_certificate(layout,at,count):
  fresh_certificate(Span.table(Merge.fresh(layout)),count,at,Span.codec_roof_span_fresh_reads(layout,count,at))

def replay_address(+slot: U32,+count: Nat,
  count_ok: {Nat.is_le(count,Bits.word_range(32n)) == True{} : Bool},
  slot_ok: {Nat.is_le(1n+U32.to_nat(slot),count) == True{} : Bool}) ->
  {Span.advance(U32.to_nat(slot),0) == slot : U32}:
  +index = U32.to_nat(slot)
  +address = U32.from_nat(index)
  Equal.trans(U32,Span.advance(index,0),address,slot,SpanProof.advance_zero(index),
    LayoutProof.native_value_injective(address,slot,
      Bits.u32_from_nat_exact(index,A.le_trans(1n+index,count,Bits.word_range(32n),slot_ok,count_ok))))

def relocate(-table: Array<Merge.Slot>,+span: Merge.Span,+read: U32,+slot: U32,
  exact: {read == slot : U32},
  hold: Laws.Skipped(table,read,Write.included(span,U32.to_nat(read)))) ->
  Laws.Skipped(table,slot,Write.included(span,U32.to_nat(slot))):
  %exact : Laws.Skipped(table,_,Write.included(span,U32.to_nat(_)))
  hold

def native_open(-table: Array<Merge.Slot>,+span: Merge.Span,+slot: U32,+count: Nat,
  count_ok: {Nat.is_le(count,Bits.word_range(32n)) == True{} : Bool},
  +slot_ok: {Nat.is_le(1n+U32.to_nat(slot),count) == True{} : Bool},
  outside: Write.Outside(span,slot),
  evidence: Laws.Invariant(table,span,0,count)) -> Write.OpenAt(table,slot):
  +read = Span.advance(U32.to_nat(slot),0)
  +exact = replay_address(slot,count,count_ok,slot_ok)
  hold = at_offset(U32.to_nat(slot),count,table,span,0,slot_ok,evidence)
  outside_read(table,span,slot,outside,relocate(table,span,read,slot,exact,hold))
def last_le(+index: Nat,+total: Nat, fits: {Nat.is_lt(index,total) == True{} : Bool}) ->
  {Nat.is_le(index,Nat.sub(total,1n)) == True{} : Bool}:
  match index total:
    case 0n 0n: {==}
    case 1n+k 0n: Empty.absurd({Nat.is_le(1n+k,0n) == True{} : Bool},A.false_true(fits))
    case _ 1n+k:
      A.le_right(index,k,Nat.sub(k,0n),Equal.sym(Nat,Nat.sub(k,0n),k,A.sub_zero(k)),A.lt_succ_le(index,1n+k,fits))

def open_before(-table: Array<Merge.Slot>,+span: Merge.Span,+depth: Nat,+read: U32,
  +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, read_ok: Laws.Fits(depth,read),
  whole: Laws.Invariant(table,span,0,Bits.word_range(depth))) ->
  Write.Outside(span,read) -> Write.OpenAt(table,read):
  outside => native_open(table,span,read,Bits.word_range(depth),AP.range_monotone(depth,32n,A.le_step(depth,31n,depth_ok)),
    A.lt_succ_le(U32.to_nat(read),Bits.word_range(depth),read_ok),outside,whole)

def insert_limit(plan: Merge.Layout) -> Nat:
  Merge.Layout{_,_,limit,_,_} = plan
  limit

def Preserved(+depth: Nat,+read: U32,-result: Maybe<&1,Merge.Layer>) -> Type:
  Write.OpenOnSuccess(read,result) & Laws.Bounded(depth,result)

def open_result(+depth: Nat,+read: U32,-result: Maybe<&1,Merge.Layer>, proof: Preserved(depth,read,result)) ->
  Write.OpenOnSuccess(read,result):
  (open,_) = proof
  open

def saved(fits: Bool,+depth: Nat,-table: Array<Merge.Slot>,+at: U32,+size: Merge.Sizes,+span: Merge.Span,+entry: Merge.Slot,
  shaped: Addr.AtDepth(Merge.Slot,depth,Array.set(Merge.Slot,table,at,entry)),
  bounded: Span.Within(span,Laws.last_slot(depth))) -> Laws.Bounded(depth,Merge.save(fits,at,table,size,span,entry)):
  match fits:
    case False{}: Unit{}
    case True{}: (shaped,bounded)

def extended(+at: U32,+depth: Nat,+span: Merge.Span,
  proof: Span.Contains(Merge.include_slot(U32.to_nat(at),span),U32.to_nat(at)) &
    Span.Within(Merge.include_slot(U32.to_nat(at),span),Laws.last_slot(depth)) &
    (@+index: Nat -> Span.Contains(span,index) -> Span.Contains(Merge.include_slot(U32.to_nat(at),span),index))) ->
  Span.Within(Merge.include_slot(U32.to_nat(at),span),Laws.last_slot(depth)):
  (_,extent,_) = proof
  extent

def placed(+tree: U.Tree<Merge.Slot>,+depth: Nat,+at: U32,+used: Nat,+bins: Nat,+limit: Nat,+bin_limit: Nat,+key: Merge.Key,
  +weights: +List<Weights.Bin>,+span: Merge.Span,at_ok: Laws.Fits(depth,at),
  shaped: Addr.AtDepth(Merge.Slot,depth,U.build(Merge.Slot,tree)),
  bounded: Span.Within(span,Laws.last_slot(depth))) ->
  Laws.Bounded(depth,Merge.place(U.build(Merge.Slot,tree),at,used,bins,limit,bin_limit,key,weights,span)):
  +size = List.length(&2,Weights.Bin,weights)
  +total = Nat.add(bins,size)
  +entry : Merge.Slot = Merge.Used{key,weights,size}
  saved(Bool.and(Nat.is_lt(used,limit),Nat.is_le(total,bin_limit)),depth,U.build(Merge.Slot,tree),at,Merge.Size{1n+used,total},
    Merge.include_slot(U32.to_nat(at),span),entry,
    Addr.codec_array_set_preserves_depth(~Merge.Slot,depth,U.build(Merge.Slot,tree),at,entry,shaped),
    extended(at,depth,span,Span.codec_roof_span_write_bounds(U32.to_nat(at),span,Laws.last_slot(depth),
      last_le(U32.to_nat(at),Bits.word_range(depth),at_ok),bounded)))

def replaced(+tree: U.Tree<Merge.Slot>,+depth: Nat,+at: U32,+used: Nat,+bins: Nat,+limit: Nat,+key: Merge.Key,
  +weights: +List<Weights.Bin>,+span: Merge.Span,
  shaped: Addr.AtDepth(Merge.Slot,depth,U.build(Merge.Slot,tree)),
  bounded: Span.Within(span,Laws.last_slot(depth))) ->
  Laws.Bounded(depth,Merge.replace_weights(at,U.build(Merge.Slot,tree),used,bins,limit,key,weights,span)):
  +size = List.length(&2,Weights.Bin,weights)
  +total = Nat.add(bins,size)
  +entry : Merge.Slot = Merge.Used{key,weights,size}
  saved(Nat.is_le(total,limit),depth,U.build(Merge.Slot,tree),at,Merge.Size{used,total},span,entry,
    Addr.codec_array_set_preserves_depth(~Merge.Slot,depth,U.build(Merge.Slot,tree),at,entry,shaped),bounded)

def compared(~join: +List<Weights.Bin> -> +List<Weights.Bin> -> +List<Weights.Bin>,-m: Merge.Layer -> Maybe<&1,Merge.Layer>,+tree: U.Tree<Merge.Slot>,+depth: Nat,+span: Merge.Span,+used: Nat,+bins: Nat,
  +at: U32,+read: U32,+bin_limit: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,
  +old: Merge.Key,+previous: +List<Weights.Bin>,+prior_size: Nat,+same: Bool,
  +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, +at_ok: Laws.Fits(depth,at), +read_ok: Laws.Fits(depth,read),
  +within: Span.Within(span,Laws.last_slot(depth)),
  +shape: Addr.AtDepth(Merge.Slot,depth,U.build(Merge.Slot,tree)),
  width: {Update.extent(Merge.Slot,U.build(Merge.Slot,tree)) == Addr.width(depth) : U32},
  +evidence: Laws.Invariant(U.build(Merge.Slot,tree),span,0,Bits.word_range(depth)),
  observation: {Array.get(Merge.Slot,U.build(Merge.Slot,tree),at) == (U.build(Merge.Slot,tree),Merge.Used{old,previous,prior_size}) : Array<Merge.Slot> & Merge.Slot},
  collision: Span.Within(span,Laws.last_slot(depth)) -> Addr.AtDepth(Merge.Slot,depth,U.build(Merge.Slot,tree)) ->
    Preserved(depth,read,m(Merge.Layer{U.build(Merge.Slot,tree),Merge.Size{used,bins},span}))) ->
  Preserved(depth,read,Merge.try_equal(~join,same,at,U.build(Merge.Slot,tree),Merge.Size{used,bins},bin_limit,previous,prior_size,key,weights,span,m)):
  match same:
    case False{}: collision(within,shape)
    case True{}:
      +joined = join(previous,weights)
      (Write.codec_roof_span_replace_open(U.build(Merge.Slot,tree),depth,at,read,used,Nat.sub(bins,prior_size),bin_limit,key,joined,span,depth_ok,at_ok,read_ok,
        Write.codec_roof_span_used_covered(U.build(Merge.Slot,tree),span,at,old,previous,prior_size,observation,open_before(U.build(Merge.Slot,tree),span,depth,at,depth_ok,at_ok,evidence)),
        width,shape,open_before(U.build(Merge.Slot,tree),span,depth,read,depth_ok,read_ok,evidence)),
        replaced(tree,depth,at,used,Nat.sub(bins,prior_size),bin_limit,key,joined,span,shape,within))

def result(~join: +List<Weights.Bin> -> +List<Weights.Bin> -> +List<Weights.Bin>,-m: Merge.Layer -> Maybe<&1,Merge.Layer>,+tree: U.Tree<Merge.Slot>,+depth: Nat,+span: Merge.Span,+sizes: Merge.Sizes,
  +at: U32,+read: U32,+limit: Nat,+bin_limit: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>, +found: Merge.Slot,
  +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, +at_ok: Laws.Fits(depth,at), +read_ok: Laws.Fits(depth,read),
  +within: Span.Within(span,Laws.last_slot(depth)),
  +shape: Addr.AtDepth(Merge.Slot,depth,U.build(Merge.Slot,tree)),
  width: {Update.extent(Merge.Slot,U.build(Merge.Slot,tree)) == Addr.width(depth) : U32},
  +evidence: Laws.Invariant(U.build(Merge.Slot,tree),span,0,Bits.word_range(depth)),
  observation: {Array.get(Merge.Slot,U.build(Merge.Slot,tree),at) == (U.build(Merge.Slot,tree),found) : Array<Merge.Slot> & Merge.Slot},
  collision: Span.Within(span,Laws.last_slot(depth)) -> Addr.AtDepth(Merge.Slot,depth,U.build(Merge.Slot,tree)) ->
    Preserved(depth,read,m(Merge.Layer{U.build(Merge.Slot,tree),sizes,span}))) ->
  Preserved(depth,read,Merge.insert_at(~join,at,limit,bin_limit,key,weights,sizes,(U.build(Merge.Slot,tree),found),span,m)):
  match sizes found:
    case Merge.Size{+used,+bins} Merge.Open{}:
      (Write.codec_roof_span_place_open(U.build(Merge.Slot,tree),depth,at,read,used,bins,limit,bin_limit,key,weights,span,Laws.last_slot(depth),depth_ok,at_ok,read_ok,
        last_le(U32.to_nat(at),Bits.word_range(depth),at_ok),within,width,shape,open_before(U.build(Merge.Slot,tree),span,depth,read,depth_ok,read_ok,evidence)),
        placed(tree,depth,at,used,bins,limit,bin_limit,key,weights,span,at_ok,shape,within))
    case Merge.Size{+used,+bins} Merge.Used{+old,+previous,+prior_size}:
      compared(~join,m,tree,depth,span,used,bins,at,read,bin_limit,key,weights,old,previous,prior_size,Merge.same(key,old),depth_ok,at_ok,read_ok,within,shape,width,evidence,observation,collision)

def after_read(~join: +List<Weights.Bin> -> +List<Weights.Bin> -> +List<Weights.Bin>,
  -m: Merge.Layer -> Maybe<&1,Merge.Layer>,+tree: U.Tree<Merge.Slot>,+depth: Nat,+span: Merge.Span,+sizes: Merge.Sizes,
  +at: U32,+read: U32,+limit: Nat,+bin_limit: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, at_ok: Laws.Fits(depth,at), read_ok: Laws.Fits(depth,read),
  +within: Span.Within(span,Laws.last_slot(depth)),
  +shape: Addr.AtDepth(Merge.Slot,depth,U.build(Merge.Slot,tree)),
  width: {Update.extent(Merge.Slot,U.build(Merge.Slot,tree)) == Addr.width(depth) : U32},
  evidence: Laws.Invariant(U.build(Merge.Slot,tree),span,0,Bits.word_range(depth)),
  seen: U.ReadAt(Merge.Slot,U.build(Merge.Slot,tree),Update.extent(Merge.Slot,U.build(Merge.Slot,tree)),at),
  collision: Span.Within(span,Laws.last_slot(depth)) -> Addr.AtDepth(Merge.Slot,depth,U.build(Merge.Slot,tree)) ->
    Preserved(depth,read,m(Merge.Layer{U.build(Merge.Slot,tree),sizes,span}))) ->
  Preserved(depth,read,Merge.insert_at(~join,at,limit,bin_limit,key,weights,sizes,Array.get(Merge.Slot,U.build(Merge.Slot,tree),at),span,m)):
  (+found,(+observed,_)) = seen
  %Equal.sym(Array<Merge.Slot> & Merge.Slot,Array.get(Merge.Slot,U.build(Merge.Slot,tree),at),(U.build(Merge.Slot,tree),found),observed) :
    Preserved(depth,read,Merge.insert_at(~join,at,limit,bin_limit,key,weights,sizes,_,span,m))
  result(~join,m,tree,depth,span,sizes,at,read,limit,bin_limit,key,weights,found,depth_ok,at_ok,read_ok,within,shape,width,evidence,observed,collision)

def loop(~join: +List<Weights.Bin> -> +List<Weights.Bin> -> +List<Weights.Bin>,
  left: Nat,+tree: U.Tree<Merge.Slot>,+depth: Nat,+span: Merge.Span,+sizes: Merge.Sizes,+at: U32,+read: U32,
  +bins: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,
  +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, at_ok: Laws.Fits(depth,at), +read_ok: Laws.Fits(depth,read),
  +within: Span.Within(span,Laws.last_slot(depth)),
  +shape: Addr.AtDepth(Merge.Slot,depth,U.build(Merge.Slot,tree)),
  +width: {Update.extent(Merge.Slot,U.build(Merge.Slot,tree)) == Addr.width(depth) : U32},
  +evidence: Laws.Invariant(U.build(Merge.Slot,tree),span,0,Bits.word_range(depth))) ->
  Preserved(depth,read,Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{U.build(Merge.Slot,tree),sizes,span})):
  match left:
    case 0n: (Unit{},Unit{})
    case 1n++k:
      +plan = Merge.layout_limited(depth,bins)
      +advance = Merge.next_slot(plan,at)
      after_read(~join,layer => Merge.insert_with(~join,k,advance,plan,key,weights,layer),
        tree,depth,span,sizes,at,read,insert_limit(plan),bins,key,weights,
        depth_ok,at_ok,read_ok,within,shape,width,evidence,
        U.native_read_at_known_size(Merge.Slot,U.build(Merge.Slot,tree),Update.extent(Merge.Slot,U.build(Merge.Slot,tree)),at,
          U.size_matches(Merge.Slot,U.build(Merge.Slot,tree))),
        bounded => perfect => loop(~join,k,tree,depth,span,sizes,advance,read,bins,key,weights,depth_ok,
          WriteProof.natural_bound(depth,bins,advance,depth_ok,Layout.codec_roof_merge_next_in_range(depth,bins,at,depth_ok)),
          read_ok,bounded,perfect,width,evidence))

def transfer_evidence(-table: Array<Merge.Slot>,+tree: U.Tree<Merge.Slot>,+span: Merge.Span,+depth: Nat,
  same: {U.build(Merge.Slot,tree) == table : Array<Merge.Slot>},
  evidence: Laws.Invariant(table,span,0,Bits.word_range(depth))) -> Laws.Invariant(U.build(Merge.Slot,tree),span,0,Bits.word_range(depth)):
  %Equal.sym(Array<Merge.Slot>,U.build(Merge.Slot,tree),table,same) : Laws.Invariant(_,span,0,Bits.word_range(depth))
  evidence

def insert_snapshot(~join: +List<Weights.Bin> -> +List<Weights.Bin> -> +List<Weights.Bin>,left: Nat,-table: Array<Merge.Slot>,+depth: Nat,+span: Merge.Span,+sizes: Merge.Sizes,+at: U32,+read: U32,
  +bins: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, at_ok: Laws.Fits(depth,at), read_ok: Laws.Fits(depth,read),
  +within: Span.Within(span,Laws.last_slot(depth)),
  +shape: Addr.AtDepth(Merge.Slot,depth,table),
  width: {Update.extent(Merge.Slot,table) == Addr.width(depth) : U32},
  evidence: Laws.Invariant(table,span,0,Bits.word_range(depth)),
  saved: U.Snapshot(Merge.Slot,table)) ->
  Preserved(depth,read,Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{table,sizes,span})):
  (+tree,+same) = saved
  %same : Preserved(depth,read,Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{_,sizes,span}))
  loop(~join,left,tree,depth,span,sizes,at,read,bins,key,weights,depth_ok,at_ok,read_ok,within,
    AP.transport_depth(Merge.Slot,depth,U.build(Merge.Slot,tree),table,same,shape),
    WriteProof.width_on_tree(table,tree,depth,same,width),
    transfer_evidence(table,tree,span,depth,same,evidence))


def Laws.codec_roof_merge_insert_open(join,left,table,depth,span,sizes,at,read,bins,key,weights,depth_ok,at_ok,read_ok,within,shape,width,evidence):
  -result = Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{table,sizes,span})
  open_result(depth,read,result,insert_snapshot(~join,left,table,depth,span,sizes,at,read,bins,key,weights,
    depth_ok,at_ok,read_ok,within,shape,width,evidence,U.snapshot(Merge.Slot,table)))

def skip_decided(+inside: Bool,-table: Array<Merge.Slot>,+span: Merge.Span,+read: U32,
  exact: {Write.included(span,U32.to_nat(read)) == inside : Bool},
  open_outside: Write.Outside(span,read) -> Write.OpenAt(table,read)) ->
  Laws.Skipped(table,read,inside):
  match inside:
    case True{}: Unit{}
    case False{}: open_outside(exact)

def moved_witness(-target: Array<Merge.Slot>,+target_span: Merge.Span,+target_sizes: Merge.Sizes,+read: U32,
  -result: Maybe<&1,Merge.Layer>,
  same: {result == Some{Merge.Layer{target,target_sizes,target_span}} : Maybe<&1,Merge.Layer>},
  witness: Write.OpenOnSuccess(read,result)) ->
  Write.OpenInLayer(read,Merge.Layer{target,target_sizes,target_span}):
  %same : Write.OpenOnSuccess(read,_)
  witness

def observed_success(-target: Array<Merge.Slot>,+target_span: Merge.Span,+target_sizes: Merge.Sizes,+read: U32,
  -result: Maybe<&1,Merge.Layer>,
  same: {result == Some{Merge.Layer{target,target_sizes,target_span}} : Maybe<&1,Merge.Layer>},
  witness: Write.OpenOnSuccess(read,result)) ->
  Laws.Skipped(target,read,Write.included(target_span,U32.to_nat(read))):
  skip_decided(Write.included(target_span,U32.to_nat(read)),target,target_span,read,{==},
    moved_witness(target,target_span,target_sizes,read,result,same,witness))

def advance_one(+offset: Nat,+start: U32) ->
  {Span.advance(1n+offset,start) == U32.add(Span.advance(offset,start),1) : U32}:
  match offset:
    case 0n: {==}
    case 1n+k: advance_one(k,U32.add(start,1))

def min_le_sum(+a: Nat,+b: Nat) -> {Nat.is_le(b,Nat.add(a,b)) == True{} : Bool}:
  match a:
    case 0n: A.le_refl(b)
    case 1n+k: A.le_step(b,Nat.add(k,b),min_le_sum(k,b))

def head_in_range(+k: Nat,+offset: Nat,+limit: Nat,
  range: {Nat.is_le(Nat.add(1n+k,offset),limit) == True{} : Bool}) ->
  {Nat.is_le(1n+offset,limit) == True{} : Bool}:
  A.le_trans(1n+offset,Nat.add(1n+k,offset),limit,min_le_sum(k,offset),range)

def tail_in_range(+k: Nat,+offset: Nat,+limit: Nat,
  range: {Nat.is_le(Nat.add(1n+k,offset),limit) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(k,1n+offset),limit) == True{} : Bool}:
  A.le_left(Nat.add(1n+k,offset),Nat.add(k,1n+offset),limit,
    Equal.sym(Nat,Nat.add(k,1n+offset),1n+Nat.add(k,offset),A.add_succ(k,offset)),range)

def read_range(+offset: Nat,+depth: Nat,+depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},
  +bounds: {Nat.is_le(1n+offset,Bits.word_range(depth)) == True{} : Bool}) ->
  Laws.Fits(depth,Span.advance(offset,0)):
  +read = Span.advance(offset,0)
  +at = U32.from_nat(offset)
  +cap = Bits.word_range(depth)
  +nat = U32.to_nat(read)
  +enough = AP.range_monotone(depth,32n,A.le_step(depth,31n,depth_ok))
  +numeric = Equal.trans(Nat,nat,U32.to_nat(at),offset,
    Equal.cong(U32,Nat,U32.to_nat,read,at,SpanProof.advance_zero(offset)),
    Bits.u32_from_nat_exact(offset,A.le_trans(1n+offset,cap,Bits.word_range(32n),bounds,enough)))
  Equal.trans(Bool,Nat.is_lt(nat,cap),Nat.is_lt(offset,cap),True{},
    Equal.cong(Nat,Bool,idx => Nat.is_lt(idx,cap),nat,offset,numeric),
    AP.successor_le_lt(offset,cap,bounds))

def next_reads(-table: Array<Merge.Slot>,+span: Merge.Span,+offset: Nat,+count: Nat,
  reads: Laws.Invariant(table,span,Span.advance(1n+offset,0),count)) ->
  Laws.Invariant(table,span,U32.add(Span.advance(offset,0),1),count):
  %advance_one(offset,0) : Laws.Invariant(table,span,_,count)
  reads

def build_result(~join: +List<Weights.Bin> -> +List<Weights.Bin> -> +List<Weights.Bin>,
  count: Nat,+offset: Nat,+left: Nat,+tree: U.Tree<Merge.Slot>,+depth: Nat,+span: Merge.Span,+sizes: Merge.Sizes,+at: U32,
  +bins: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,-target: Array<Merge.Slot>,+target_span: Merge.Span,+target_sizes: Merge.Sizes,
  +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, +at_ok: Laws.Fits(depth,at),
  +within: Span.Within(span,Laws.last_slot(depth)),
  +shape: Addr.AtDepth(Merge.Slot,depth,U.build(Merge.Slot,tree)),
  +width: {Update.extent(Merge.Slot,U.build(Merge.Slot,tree)) == Addr.width(depth) : U32},
  +evidence: Laws.Invariant(U.build(Merge.Slot,tree),span,0,Bits.word_range(depth)),
  +range: {Nat.is_le(Nat.add(count,offset),Bits.word_range(depth)) == True{} : Bool},
  +same: {Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}) ==
    Some{Merge.Layer{target,target_sizes,target_span}} : Maybe<&1,Merge.Layer>}) ->
  Laws.Invariant(target,target_span,Span.advance(offset,0),count):
  match count:
    case 0n: Unit{}
    case 1n++k:
      +read = Span.advance(offset,0)
      -result = Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{U.build(Merge.Slot,tree),sizes,span})
      +current = observed_success(target,target_span,target_sizes,read,result,same,
        open_result(depth,read,result,loop(~join,left,tree,depth,span,sizes,at,read,bins,key,weights,depth_ok,at_ok,
          read_range(offset,depth,depth_ok,head_in_range(k,offset,Bits.word_range(depth),range)),
          within,shape,width,evidence)))
      (current,
        next_reads(target,target_span,offset,k,build_result(~join,k,1n+offset,left,tree,depth,span,sizes,at,bins,key,weights,target,target_span,target_sizes,
          depth_ok,at_ok,within,shape,width,evidence,tail_in_range(k,offset,Bits.word_range(depth),range),same)))

def layout_range(+depth: Nat,+bins: Nat,+read: U32,+depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},
  fits: Laws.Fits(depth,read)) -> Layout.InRange(Merge.layout_limited(depth,bins),read):
  +index = U32.to_nat(read)
  +slots = Layout.slots(Merge.layout_limited(depth,bins))
  +cap = Bits.word_range(depth)
  Equal.trans(Bool,Nat.is_lt(index,slots),Nat.is_lt(index,cap),True{},
    Equal.cong(Nat,Bool,n => Nat.is_lt(index,n),slots,cap,Layout.codec_roof_merge_layout_width(depth,bins,depth_ok)),
    fits)

def seed_certificate(count: Nat,+offset: Nat,+depth: Nat,+bins: Nat,+key: Merge.Key,
  +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},
  +range: {Nat.is_le(Nat.add(count,offset),Bits.word_range(depth)) == True{} : Bool}) ->
  Laws.Invariant(Span.table(Merge.seeded_layer(Merge.layout_limited(depth,bins),key)),
    Laws.seed_span(Merge.layout_limited(depth,bins),key),Span.advance(offset,0),count):
  match count:
    case 0n: Unit{}
    case 1n++k:
      +plan = Merge.layout_limited(depth,bins)
      +span = Laws.seed_span(plan,key)
      +read = Span.advance(offset,0)
      -table = Span.table(Merge.seeded_layer(plan,key))
      +fits = read_range(offset,depth,depth_ok,head_in_range(k,offset,Bits.word_range(depth),range))
      (skip_decided(Write.included(span,U32.to_nat(read)),table,span,read,{==},
          Write.codec_roof_span_seed_open(depth,bins,read,key,depth_ok,layout_range(depth,bins,read,depth_ok,fits))),
        next_reads(table,span,offset,k,seed_certificate(k,1n+offset,depth,bins,key,depth_ok,
          tail_in_range(k,offset,Bits.word_range(depth),range))))

def reroute_success(~join: +List<Weights.Bin> -> +List<Weights.Bin> -> +List<Weights.Bin>,
  +left: Nat,-source: Array<Merge.Slot>,+tree: U.Tree<Merge.Slot>,+source_span: Merge.Span,+sizes: Merge.Sizes,+at: U32,
  +depth: Nat,+bins: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,-target: Array<Merge.Slot>,+target_span: Merge.Span,+target_sizes: Merge.Sizes,
  same: {U.build(Merge.Slot,tree) == source : Array<Merge.Slot>},
  succeeded: {Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{source,sizes,source_span}) ==
    Some{Merge.Layer{target,target_sizes,target_span}} : Maybe<&1,Merge.Layer>}) ->
  {Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{U.build(Merge.Slot,tree),sizes,source_span}) ==
    Some{Merge.Layer{target,target_sizes,target_span}} : Maybe<&1,Merge.Layer>}:
  %Equal.sym(Array<Merge.Slot>,U.build(Merge.Slot,tree),source,same) :
    {Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{_,sizes,source_span}) ==
      Some{Merge.Layer{target,target_sizes,target_span}} : Maybe<&1,Merge.Layer>}
  succeeded

def bounded_result(+depth: Nat,+read: U32,-result: Maybe<&1,Merge.Layer>, proof: Preserved(depth,read,result)) ->
  Laws.Bounded(depth,result):
  (_,bounds) = proof
  bounds

def move_bounds(+depth: Nat,-target: Array<Merge.Slot>,+span: Merge.Span,+sizes: Merge.Sizes,-result: Maybe<&1,Merge.Layer>,
  same: {result == Some{Merge.Layer{target,sizes,span}} : Maybe<&1,Merge.Layer>},
  bounds: Laws.Bounded(depth,result)) -> Laws.Bounded(depth,Some{Merge.Layer{target,sizes,span}}):
  %same : Laws.Bounded(depth,_)
  bounds

def certify_snapshot(~join: +List<Weights.Bin> -> +List<Weights.Bin> -> +List<Weights.Bin>,
  +left: Nat,-source: Array<Merge.Slot>,+source_span: Merge.Span,+sizes: Merge.Sizes,+at: U32,
  +depth: Nat,+bins: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,-target: Array<Merge.Slot>,+target_span: Merge.Span,+target_sizes: Merge.Sizes,
  +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, +at_ok: Laws.Fits(depth,at),
  +within: Span.Within(source_span,Laws.last_slot(depth)),
  +shape: Addr.AtDepth(Merge.Slot,depth,source),
  +width: {Update.extent(Merge.Slot,source) == Addr.width(depth) : U32},
  +evidence: Laws.Invariant(source,source_span,0,Bits.word_range(depth)),
  succeeded: {Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{source,sizes,source_span}) ==
    Some{Merge.Layer{target,target_sizes,target_span}} : Maybe<&1,Merge.Layer>},
  saved: U.Snapshot(Merge.Slot,source)) ->
  Laws.Bounded(depth,Some{Merge.Layer{target,target_sizes,target_span}}) &
    Laws.Invariant(target,target_span,0,Bits.word_range(depth)):
  (+tree,+same) = saved
  +count = Bits.word_range(depth)
  +seed_shape = AP.transport_depth(Merge.Slot,depth,U.build(Merge.Slot,tree),source,same,shape)
  +seed_width = WriteProof.width_on_tree(source,tree,depth,same,width)
  +cert = transfer_evidence(source,tree,source_span,depth,same,evidence)
  +success = reroute_success(~join,left,source,tree,source_span,sizes,at,depth,bins,key,weights,target,target_span,target_sizes,same,succeeded)
  -result = Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{U.build(Merge.Slot,tree),sizes,source_span})
  (move_bounds(depth,target,target_span,target_sizes,result,success,
      bounded_result(depth,at,result,loop(~join,left,tree,depth,source_span,sizes,at,at,bins,key,weights,depth_ok,at_ok,at_ok,within,seed_shape,seed_width,cert))),
    build_result(~join,count,0n,left,tree,depth,source_span,sizes,at,bins,key,weights,target,target_span,target_sizes,depth_ok,at_ok,within,
      seed_shape,seed_width,cert,
      A.le_left(count,Nat.add(count,0n),count,Equal.sym(Nat,Nat.add(count,0n),count,A.add_zero(count)),A.le_refl(count)),success))

def Laws.codec_roof_merge_seed_certificate(depth,bins,key,depth_ok):
  +count = Bits.word_range(depth)
  +at = Merge.seed_slot(Merge.layout_limited(depth,bins),key)
  +index = U32.to_nat(at)
  +fits = WriteProof.natural_bound(depth,bins,at,depth_ok,Layout.codec_roof_merge_seed_in_range(depth,bins,key,depth_ok))
  +entry : Merge.Slot = Merge.Used{key,Weights.seed(),1n}
  ((Addr.codec_array_set_preserves_depth(~Merge.Slot,depth,Array.new(Merge.Slot,depth,Merge.Open{}),at,entry,
      Addr.codec_array_allocate_depth(Merge.Slot,depth,Merge.Open{})),
    (A.le_refl(index),last_le(index,count,fits))),
    seed_certificate(count,0n,depth,bins,key,depth_ok,
      A.le_left(count,Nat.add(count,0n),count,Equal.sym(Nat,Nat.add(count,0n),count,A.add_zero(count)),A.le_refl(count))))

def Laws.codec_roof_merge_insert_certificate(join,left,source,source_span,sizes,at,depth,bins,key,weights,target,target_span,target_sizes,depth_ok,at_ok,within,shape,width,evidence,succeeded):
  certify_snapshot(~join,left,source,source_span,sizes,at,depth,bins,key,weights,target,target_span,target_sizes,
    depth_ok,at_ok,within,shape,width,evidence,succeeded,U.snapshot(Merge.Slot,source))
