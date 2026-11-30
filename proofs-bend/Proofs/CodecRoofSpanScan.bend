import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./CodecRoofSpanScanLaws.bend as Laws
import ./CodecRoofSpanInsert.bend as Impl
import ./CodecRoofSpanInsertLaws.bend as Insert
import ./CodecRoofSpan.bend as SpanProof
import ./CodecRoofSpanLaws.bend as Span
import ./CodecRoofSpanWriteLaws.bend as Write
import ./CodecArrayAddress.bend as AP
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayUpdate.bend as U
import ./CodecArrayUpdateLaws.bend as Update

def reverse_le_false(+small: Nat,+large: Nat, lower: {Nat.is_lt(small,large) == True{} : Bool}) ->
  {Nat.is_le(large,small) == False{} : Bool}:
  match small large:
    case 0n 0n: Empty.absurd({True{} == False{} : Bool},A.false_true(lower))
    case 0n 1n+k: {==}
    case 1n+k 0n: Empty.absurd({True{} == False{} : Bool},A.false_true(lower))
    case 1n++a 1n++b: reverse_le_false(a,b,lower)

def leading_outside(+first: Nat,+last: Nat,+read: U32,
  strict: {Nat.is_lt(U32.to_nat(read),first) == True{} : Bool}) -> Write.Outside(Merge.Covered{first,last},read):
  +previous = U32.to_nat(read)
  Equal.cong(Bool,Bool,left => Bool.and(left,Nat.is_le(previous,last)),Nat.is_le(first,previous),False{},reverse_le_false(previous,first,strict))

def read_index(+offset: Nat, within: {Nat.is_le(1n+offset,Bits.word_range(32n)) == True{} : Bool}) ->
  {U32.to_nat(Span.advance(offset,0)) == offset : Nat}:
  +read = Span.advance(offset,0)
  +at = U32.from_nat(offset)
  Equal.trans(Nat,U32.to_nat(read),U32.to_nat(at),offset,
    Equal.cong(U32,Nat,U32.to_nat,read,at,SpanProof.advance_zero(offset)),Bits.u32_from_nat_exact(offset,within))

def bounded_open(-table: Array<Merge.Slot>,+span: Merge.Span,+offset: Nat,+depth: Nat,
  +count_ok: {Nat.is_le(Bits.word_range(depth),Bits.word_range(32n)) == True{} : Bool},
  +in_cap: {Nat.is_le(1n+offset,Bits.word_range(depth)) == True{} : Bool},
  outside: {U32.to_nat(Span.advance(offset,0)) == offset : Nat} -> Write.Outside(span,Span.advance(offset,0)),
  evidence: Insert.Invariant(table,span,0,Bits.word_range(depth))) ->
  Write.OpenAt(table,Span.advance(offset,0)):
  +total = Bits.word_range(depth)
  +read = Span.advance(offset,0)
  +value = U32.to_nat(read)
  +same = read_index(offset,A.le_trans(1n+offset,total,Bits.word_range(32n),in_cap,count_ok))
  +fit = A.le_left(1n+offset,1n+value,total,Equal.cong(Nat,Nat,n => 1n+n,offset,value,Equal.sym(Nat,value,offset,same)),in_cap)
  Impl.native_open(table,span,read,total,count_ok,fit,outside(same),evidence)

def leading_one(-table: Array<Merge.Slot>,+first: Nat,+last: Nat,+offset: Nat,+depth: Nat,
  +count_ok: {Nat.is_le(Bits.word_range(depth),Bits.word_range(32n)) == True{} : Bool},
  cap: {Nat.is_le(first,Bits.word_range(depth)) == True{} : Bool},
  +before: {Nat.is_le(1n+offset,first) == True{} : Bool},
  evidence: Insert.Invariant(table,Merge.Covered{first,last},0,Bits.word_range(depth))) ->
  Write.OpenAt(table,Span.advance(offset,0)):
  +read = Span.advance(offset,0)
  +value = U32.to_nat(read)
  bounded_open(table,Merge.Covered{first,last},offset,depth,count_ok,A.le_trans(1n+offset,first,Bits.word_range(depth),before,cap),
    same => leading_outside(first,last,read,
      Equal.trans(Bool,Nat.is_lt(value,first),Nat.is_lt(offset,first),True{},
        Equal.cong(Nat,Bool,n => Nat.is_lt(n,first),value,offset,same),AP.successor_le_lt(offset,first,before))),
    evidence)

def next_open(-table: Array<Merge.Slot>,+offset: Nat,+count: Nat,
  reads: Span.OpenReads(table,Span.advance(1n+offset,0),count)) ->
  Span.OpenReads(table,U32.add(Span.advance(offset,0),1),count):
  %Impl.advance_one(offset,0) : Span.OpenReads(table,_,count)
  reads

def leading_reads(-table: Array<Merge.Slot>,count: Nat,+offset: Nat,+first: Nat,+last: Nat,+depth: Nat,
  +count_ok: {Nat.is_le(Bits.word_range(depth),Bits.word_range(32n)) == True{} : Bool},
  +cap: {Nat.is_le(first,Bits.word_range(depth)) == True{} : Bool},
  +before: {Nat.is_le(Nat.add(count,offset),first) == True{} : Bool},
  +evidence: Insert.Invariant(table,Merge.Covered{first,last},0,Bits.word_range(depth))) ->
  Span.OpenReads(table,Span.advance(offset,0),count):
  match count:
    case 0n: Unit{}
    case 1n++k:
      (leading_one(table,first,last,offset,depth,count_ok,cap,Impl.head_in_range(k,offset,first,before),evidence),
        next_open(table,offset,k,leading_reads(table,k,1n+offset,first,last,depth,count_ok,cap,Impl.tail_in_range(k,offset,first,before),evidence)))

def no_right(test: Bool) -> {Bool.and(test,False{}) == False{} : Bool}:
  match test:
    case True{}: {==}
    case False{}: {==}

def trailing_outside(+first: Nat,+last: Nat,+read: U32,
  strict: {Nat.is_lt(last,U32.to_nat(read)) == True{} : Bool}) -> Write.Outside(Merge.Covered{first,last},read):
  +value = U32.to_nat(read)
  +left = Nat.is_le(first,value)
  +right = Nat.is_le(value,last)
  Equal.trans(Bool,Bool.and(left,right),Bool.and(left,False{}),False{},
    Equal.cong(Bool,Bool,test => Bool.and(left,test),right,False{},reverse_le_false(last,value,strict)),no_right(left))

def trailing_one(-table: Array<Merge.Slot>,+first: Nat,+last: Nat,+offset: Nat,+depth: Nat,
  +count_ok: {Nat.is_le(Bits.word_range(depth),Bits.word_range(32n)) == True{} : Bool},
  after: {Nat.is_lt(last,offset) == True{} : Bool},
  +in_cap: {Nat.is_le(1n+offset,Bits.word_range(depth)) == True{} : Bool},
  evidence: Insert.Invariant(table,Merge.Covered{first,last},0,Bits.word_range(depth))) ->
  Write.OpenAt(table,Span.advance(offset,0)):
  +read = Span.advance(offset,0)
  +value = U32.to_nat(read)
  bounded_open(table,Merge.Covered{first,last},offset,depth,count_ok,in_cap,
    same => trailing_outside(first,last,read,
      Equal.trans(Bool,Nat.is_lt(last,value),Nat.is_lt(last,offset),True{},
        Equal.cong(Nat,Bool,n => Nat.is_lt(last,n),value,offset,same),after)),
    evidence)

def trailing_reads(-table: Array<Merge.Slot>,count: Nat,+offset: Nat,+first: Nat,+last: Nat,+depth: Nat,
  +count_ok: {Nat.is_le(Bits.word_range(depth),Bits.word_range(32n)) == True{} : Bool},
  +after: {Nat.is_lt(last,offset) == True{} : Bool},
  +in_cap: {Nat.is_le(Nat.add(count,offset),Bits.word_range(depth)) == True{} : Bool},
  +evidence: Insert.Invariant(table,Merge.Covered{first,last},0,Bits.word_range(depth))) ->
  Span.OpenReads(table,Span.advance(offset,0),count):
  match count:
    case 0n: Unit{}
    case 1n++k:
      +total = Bits.word_range(depth)
      +next = AP.successor_le_lt(last,1n+offset,A.le_step(1n+last,offset,A.lt_succ_le(last,offset,after)))
      (trailing_one(table,first,last,offset,depth,count_ok,after,Impl.head_in_range(k,offset,total,in_cap),evidence),
        next_open(table,offset,k,trailing_reads(table,k,1n+offset,first,last,depth,count_ok,next,Impl.tail_in_range(k,offset,total,in_cap),evidence)))

def ReadSequence(-table: Array<Merge.Slot>,+at: U32,+count: Nat) -> Type:
  Sigma<&1,&1,+List<Merge.Slot>, values =>
    {List.length(&2,Merge.Slot,values) == count : Nat} & Span.Reads(table,at,values)>

def extend_reads(-table: Array<Merge.Slot>,+at: U32,+count: Nat,+head: Merge.Slot,
  here: {Array.get(Merge.Slot,table,at) == (table,head) : Array<Merge.Slot> & Merge.Slot},
  rest: ReadSequence(table,U32.add(at,1),count)) -> ReadSequence(table,at,1n+count):
  (+tail,(length,reads)) = rest
  (Con{head,tail},(Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,Merge.Slot,tail),count,length),(here,reads)))

def collect_one(+tree: U.Tree<Merge.Slot>,+at: U32,+count: Nat,
  next: ReadSequence(U.build(Merge.Slot,tree),U32.add(at,1),count),
  read: U.ReadAt(Merge.Slot,U.build(Merge.Slot,tree),Update.extent(Merge.Slot,U.build(Merge.Slot,tree)),at)) ->
  ReadSequence(U.build(Merge.Slot,tree),at,1n+count):
  (+head,(observed,_)) = read
  extend_reads(U.build(Merge.Slot,tree),at,count,head,observed,next)

def collect_reads(count: Nat,+tree: U.Tree<Merge.Slot>,+at: U32) -> ReadSequence(U.build(Merge.Slot,tree),at,count):
  match count:
    case 0n: ([],({==},Unit{}))
    case 1n++k:
      collect_one(tree,at,k,collect_reads(k,tree,U32.add(at,1)),
        U.native_read_at_known_size(Merge.Slot,U.build(Merge.Slot,tree),Update.extent(Merge.Slot,U.build(Merge.Slot,tree)),at,
          U.size_matches(Merge.Slot,U.build(Merge.Slot,tree))))

def collect_snapshot(-table: Array<Merge.Slot>,+count: Nat,+at: U32,snapshot: U.Snapshot(Merge.Slot,table)) ->
  ReadSequence(table,at,count):
  (+tree,+same) = snapshot
  %same : ReadSequence(_,at,count)
  collect_reads(count,tree,at)

def advance_sum(+before: Nat,+count: Nat,+start: U32) ->
  {Span.advance(Nat.add(before,count),start) == Span.advance(count,Span.advance(before,start)) : U32}:
  match before:
    case 0n: {==}
    case 1n++k: advance_sum(k,count,U32.add(start,1))

def after_interior(+first: Nat,+tail: Nat) ->
  {Span.advance(1n+Nat.add(tail,first),0) == Span.advance(1n+tail,Span.advance(first,0)) : U32}:
  +inside : Nat = 1n+tail
  +absolute = Nat.add(first,inside)
  +outside = Nat.add(inside,first)
  Equal.trans(U32,Span.advance(outside,0),Span.advance(absolute,0),Span.advance(inside,Span.advance(first,0)),
    Equal.cong(Nat,U32,n => Span.advance(n,0),outside,absolute,A.add_comm(inside,first)),
    advance_sum(first,inside,0))

def ScanSame(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,-table: Array<Merge.Slot>,+first: Nat,+inside: Nat,+after: Nat,
  +options: +List<Groups.Choice>,+step: Merge.ScanStep,-state: Merge.Metered) -> Type:
  {Span.scan(~join,~project,Nat.add(first,Nat.add(inside,after)),0,options,step,state,table) ==
    Merge.scan_span(~join,~project,Merge.Covered{first,Nat.add(inside,first)},options,step,table,state) : Merge.Metered}

def after_shift(-table: Array<Merge.Slot>,+first: Nat,+inside: Nat,+after: Nat,
  proof: Span.OpenReads(table,Span.advance(1n+Nat.add(inside,first),0),after)) ->
  Span.OpenReads(table,Span.advance(1n+inside,Span.advance(first,0)),after):
  %after_interior(first,inside) : Span.OpenReads(table,_,after)
  proof

def apply_span(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,-table: Array<Merge.Slot>,+first: Nat,+inside: Nat,+after: Nat,
  +options: +List<Groups.Choice>,+step: Merge.ScanStep,state: Merge.Metered,+head: Merge.Slot,+tail: +List<Merge.Slot>,
  length: {inside == List.length(&2,Merge.Slot,tail) : Nat},
  leading: Span.OpenReads(table,0,first),
  interior: Span.Reads(table,Span.advance(first,0),Con{head,tail}),
  trailing: Span.OpenReads(table,Span.advance(1n+List.length(&2,Merge.Slot,tail),Span.advance(first,0)),after)) ->
  ScanSame(~join,~project,table,first,inside,after,options,step,state):
  %Equal.sym(Nat,inside,List.length(&2,Merge.Slot,tail),length) : ScanSame(~join,~project,table,first,_,after,options,step,state)
  Span.codec_roof_span_scan_exact(~join,~project,first,after,head,tail,options,step,state,table,leading,interior,trailing)

def shift_by_size(-table: Array<Merge.Slot>,+first: Nat,+inside: Nat,+after: Nat,+tail: +List<Merge.Slot>,
  equal: {inside == List.length(&2,Merge.Slot,tail) : Nat},
  reads: Span.OpenReads(table,Span.advance(1n+inside,Span.advance(first,0)),after)) ->
  Span.OpenReads(table,Span.advance(1n+List.length(&2,Merge.Slot,tail),Span.advance(first,0)),after):
  %equal : Span.OpenReads(table,Span.advance(1n+_,Span.advance(first,0)),after)
  reads

def use_entries(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,-table: Array<Merge.Slot>,+first: Nat,+inside: Nat,+after: Nat,
  +options: +List<Groups.Choice>,+step: Merge.ScanStep,state: Merge.Metered,+entries: +List<Merge.Slot>,
  length: {List.length(&2,Merge.Slot,entries) == 1n+inside : Nat},
  leading: Span.OpenReads(table,0,first),
  interior: Span.Reads(table,Span.advance(first,0),entries),
  trailing: Span.OpenReads(table,Span.advance(1n+inside,Span.advance(first,0)),after)) ->
  ScanSame(~join,~project,table,first,inside,after,options,step,state):
  match entries:
    case Nil{}:
      Empty.absurd(ScanSame(~join,~project,table,first,inside,after,options,step,state),
        A.false_true(Equal.cong(Nat,Bool,n => Nat.is_lt(0n,n),0n,1n+inside,length)))
    case Con{+head,+tail}:
      +actual = List.length(&2,Merge.Slot,tail)
      +equal = Equal.cong(Nat,Nat,A.predecessor,1n+inside,1n+actual,Equal.sym(Nat,1n+actual,1n+inside,length))
      apply_span(~join,~project,table,first,inside,after,options,step,state,head,tail,equal,leading,interior,
        shift_by_size(table,first,inside,after,tail,equal,trailing))

def assemble(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,-table: Array<Merge.Slot>,+first: Nat,+inside: Nat,+after: Nat,
  +options: +List<Groups.Choice>,+step: Merge.ScanStep,state: Merge.Metered,
  leading: Span.OpenReads(table,0,first),
  interior: ReadSequence(table,Span.advance(first,0),1n+inside),
  trailing: Span.OpenReads(table,Span.advance(1n+inside,Span.advance(first,0)),after)) ->
  ScanSame(~join,~project,table,first,inside,after,options,step,state):
  (+values,(length,reads)) = interior
  use_entries(~join,~project,table,first,inside,after,options,step,state,values,length,leading,reads,trailing)

def predecessor_capacity(+capacity: Nat, positive: {Nat.is_lt(0n,capacity) == True{} : Bool}) ->
  {1n+Nat.sub(capacity,1n) == capacity : Nat}:
  match capacity:
    case 0n: Empty.absurd({1n == 0n : Nat},A.false_true(positive))
    case 1n+k: Equal.cong(Nat,Nat,n => 1n+n,Nat.sub(k,0n),k,A.sub_zero(k))

def count_terms(+first: Nat,+inside: Nat,+after: Nat,+last: Nat,+total: Nat,
  end_inside: {Nat.add(inside,first) == last : Nat},
  end_table: {Nat.add(last,after) == total : Nat}) ->
  {Nat.add(first,Nat.add(inside,after)) == total : Nat}:
  +sum = Nat.add(first,inside)
  Equal.trans(Nat,Nat.add(first,Nat.add(inside,after)),Nat.add(sum,after),total,
    Equal.sym(Nat,Nat.add(sum,after),Nat.add(first,Nat.add(inside,after)),A.add_assoc(first,inside,after)),
    Equal.trans(Nat,Nat.add(sum,after),Nat.add(last,after),total,
      Equal.cong(Nat,Nat,n => Nat.add(n,after),sum,last,Equal.trans(Nat,sum,Nat.add(inside,first),last,A.add_comm(first,inside),end_inside)),end_table))

def exact_certificate(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  -table: Array<Merge.Slot>,+depth: Nat,+first: Nat,+inside: Nat,+after: Nat,+options: +List<Groups.Choice>,+step: Merge.ScanStep,state: Merge.Metered,
  +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},
  +total_exact: {Nat.add(first,Nat.add(inside,after)) == Insert.last_slot(depth) : Nat},
  first_ok: {Nat.is_le(first,Bits.word_range(depth)) == True{} : Bool},
  trailing_ok: {Nat.is_le(Nat.add(after,1n+Nat.add(inside,first)),Bits.word_range(depth)) == True{} : Bool},
  +evidence: Insert.Invariant(table,Merge.Covered{first,Nat.add(inside,first)},0,Bits.word_range(depth)),
  snapshot: U.Snapshot(Merge.Slot,table)) ->
  Laws.FullScanSame(~join,~project,table,depth,Merge.Covered{first,Nat.add(inside,first)},options,step,state):
  +count_ok = AP.range_monotone(depth,32n,A.le_step(depth,31n,depth_ok))
  +last = Nat.add(inside,first)
  +prefix = A.le_left(first,Nat.add(first,0n),first,Equal.sym(Nat,Nat.add(first,0n),first,A.add_zero(first)),A.le_refl(first))
  Equal.trans(Merge.Metered,Span.scan(~join,~project,Insert.last_slot(depth),0,options,step,state,table),
    Span.scan(~join,~project,Nat.add(first,Nat.add(inside,after)),0,options,step,state,table),
    Merge.scan_span(~join,~project,Merge.Covered{first,last},options,step,table,state),
    Equal.cong(Nat,Merge.Metered,n => Span.scan(~join,~project,n,0,options,step,state,table),
      Insert.last_slot(depth),Nat.add(first,Nat.add(inside,after)),Equal.sym(Nat,Nat.add(first,Nat.add(inside,after)),Insert.last_slot(depth),total_exact)),
    assemble(~join,~project,table,first,inside,after,options,step,state,
      leading_reads(table,first,0n,first,last,depth,count_ok,first_ok,prefix,evidence),
      collect_snapshot(table,1n+inside,Span.advance(first,0),snapshot),
      after_shift(table,first,inside,after,
        trailing_reads(table,after,1n+last,first,last,depth,count_ok,A.le_lt(last,last,A.le_refl(last)),trailing_ok,evidence))))

def resize_reads(-table: Array<Merge.Slot>,+at: U32,+now: Nat,+wanted: Nat,
  equal: {now == wanted : Nat},
  reads: Span.OpenReads(table,at,now)) -> Span.OpenReads(table,at,wanted):
  %equal : Span.OpenReads(table,at,_)
  reads

def all_empty(-table: Array<Merge.Slot>,count: Nat,+at: U32,
  evidence: Insert.Invariant(table,Merge.NoneUsed{},at,count)) -> Span.OpenReads(table,at,count):
  match count:
    case 0n: Unit{}
    case 1n++k:
      (head,tail) = evidence
      (head,all_empty(table,k,U32.add(at,1),tail))

def empty_exact(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,-table: Array<Merge.Slot>,+depth: Nat,
  +options: +List<Groups.Choice>,+step: Merge.ScanStep,state: Merge.Metered,
  evidence: Insert.Invariant(table,Merge.NoneUsed{},0,Bits.word_range(depth))) ->
  Laws.FullScanSame(~join,~project,table,depth,Merge.NoneUsed{},options,step,state):
  +capacity = Bits.word_range(depth)
  +count : Nat = 1n+Insert.last_slot(depth)
  Span.codec_roof_span_empty_exact(~join,~project,Insert.last_slot(depth),options,step,state,table,
    resize_reads(table,0,capacity,count,
      Equal.sym(Nat,count,capacity,predecessor_capacity(capacity,AP.positive_width(depth))),
      all_empty(table,capacity,0,evidence)))

def covered_inferred(-table: Array<Merge.Slot>,+depth: Nat,+first: Nat,+native_last: Nat,+inferred_last: Nat,
  same: {inferred_last == native_last : Nat},
  evidence: Insert.Invariant(table,Merge.Covered{first,native_last},0,Bits.word_range(depth))) ->
  Insert.Invariant(table,Merge.Covered{first,inferred_last},0,Bits.word_range(depth)):
  %Equal.sym(Nat,inferred_last,native_last,same) : Insert.Invariant(table,Merge.Covered{first,_},0,Bits.word_range(depth))
  evidence

def covered_return(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,-table: Array<Merge.Slot>,+depth: Nat,+first: Nat,+native_last: Nat,+inferred_last: Nat,
  +options: +List<Groups.Choice>,+step: Merge.ScanStep,-state: Merge.Metered,
  same: {inferred_last == native_last : Nat},
  proof: Laws.FullScanSame(~join,~project,table,depth,Merge.Covered{first,inferred_last},options,step,state)) ->
  Laws.FullScanSame(~join,~project,table,depth,Merge.Covered{first,native_last},options,step,state):
  %same : Laws.FullScanSame(~join,~project,table,depth,Merge.Covered{first,_},options,step,state)
  proof

def trailing_width(+whole: Nat,+last: Nat,+after: Nat,+inferred_last: Nat,
  end_inside: {inferred_last == last : Nat},
  end_table: {Nat.add(last,after) == Nat.sub(whole,1n) : Nat},
  positive: {Nat.is_lt(0n,whole) == True{} : Bool}) ->
  {Nat.add(after,1n+inferred_last) == whole : Nat}:
  +prefix : Nat = 1n+inferred_last
  +mixed = Nat.add(prefix,after)
  +actual : Nat = 1n+Nat.add(last,after)
  +total : Nat = 1n+Nat.sub(whole,1n)
  Equal.trans(Nat,Nat.add(after,prefix),mixed,whole,A.add_comm(after,prefix),
    Equal.trans(Nat,mixed,actual,whole,
      Equal.cong(Nat,Nat,n => 1n+Nat.add(n,after),inferred_last,last,end_inside),
      Equal.trans(Nat,actual,total,whole,
        Equal.cong(Nat,Nat,n => 1n+n,Nat.add(last,after),Nat.sub(whole,1n),end_table),
        predecessor_capacity(whole,positive))))

def covered_exact(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,-table: Array<Merge.Slot>,+depth: Nat,+first: Nat,+last: Nat,
  +options: +List<Groups.Choice>,+step: Merge.ScanStep,state: Merge.Metered,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},
  +ordered: {Nat.is_le(first,last) == True{} : Bool},
  +last_ok: {Nat.is_le(last,Insert.last_slot(depth)) == True{} : Bool},
  evidence: Insert.Invariant(table,Merge.Covered{first,last},0,Bits.word_range(depth)),
  snapshot: U.Snapshot(Merge.Slot,table)) ->
  Laws.FullScanSame(~join,~project,table,depth,Merge.Covered{first,last},options,step,state):
  +bound = Insert.last_slot(depth)
  +whole = Bits.word_range(depth)
  +inside = Nat.sub(last,first)
  +after = Nat.sub(bound,last)
  +inferred_last = Nat.add(inside,first)
  +end_inside = Equal.trans(Nat,inferred_last,Nat.add(first,inside),last,A.add_comm(inside,first),A.sub_partition(last,first,ordered))
  +end_table = A.sub_partition(bound,last,last_ok)
  +fits_prefix = A.le_trans(first,last,whole,ordered,A.le_trans(last,bound,whole,last_ok,A.sub_le(whole,1n)))
  +total_exact = count_terms(first,inside,after,last,bound,end_inside,end_table)
  +suffix_count = Nat.add(after,1n+inferred_last)
  +suffix_exact = trailing_width(whole,last,after,inferred_last,end_inside,end_table,AP.positive_width(depth))
  +suffix_fits = A.le_left(whole,suffix_count,whole,Equal.sym(Nat,suffix_count,whole,suffix_exact),A.le_refl(whole))
  covered_return(~join,~project,table,depth,first,last,inferred_last,options,step,state,end_inside,
    exact_certificate(~join,~project,table,depth,first,inside,after,options,step,state,depth_ok,total_exact,fits_prefix,suffix_fits,
      covered_inferred(table,depth,first,last,inferred_last,end_inside,evidence),snapshot))

def Laws.codec_roof_span_certified_exact(join,project,span,table,depth,options,step,state,depth_ok,bounded,evidence):
  match span:
    case Merge.NoneUsed{}: empty_exact(~join,~project,table,depth,options,step,state,evidence)
    case Merge.Covered{+first,+last}:
      (ordered,within) = bounded
      covered_exact(~join,~project,table,depth,first,last,options,step,state,depth_ok,ordered,within,evidence,U.snapshot(Merge.Slot,table))


def Laws.codec_roof_scan_layer_exact(join,project,plan,options,shapes,cap,border,table,sizes,span,remaining,target,depth_ok,bounded,evidence):
  Laws.codec_roof_span_certified_exact(~join,~project,span,table,Merge.plan_depth(plan),
    Groups.choices(~Groups.representative,options),Merge.Step{plan,shapes,cap,border},Merge.Running{remaining,target},depth_ok,bounded,evidence)
