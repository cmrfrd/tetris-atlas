import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayAddress.bend as Address
import ./CodecArrayAddressLaws.bend as Addr
import ./CodecArrayMassLaws.bend as Mass
import ./CodecArrayOrderLaws.bend as Order
import ./CodecArrayUpdate.bend as U
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofSpanLaws.bend as Span
import ./CodecRoofSpan.bend as SpanProof
import ./CodecRoofSpanScan.bend as Native
import ./CodecRoofSpanInsertLaws.bend as Insert
import ./CodecRoofGroupMass.bend as GroupProof
import ./CodecRoofSpanObservation.bend as Scan
import ./CodecRoofSpanOrder.bend as OrderProof
import ./CodecRoofSpanOrderLaws.bend as Ordered
import ./CodecRoofSpanTotalLaws.bend as Laws

def sum(~weight: Merge.Slot -> Nat,slots: +List<Merge.Slot>) -> Nat:
  Order.list_sum(~Merge.Slot,~weight,Ordered.linear(slots))

def head_open(-table: Array<Merge.Slot>,+at: U32,+head: Merge.Slot,
  read: {Array.get(Merge.Slot,table,at) == (table,head) : Array<Merge.Slot> & Merge.Slot},
  empty: {Array.get(Merge.Slot,table,at) == (table,Merge.Open{}) : Array<Merge.Slot> & Merge.Slot}) ->
  {head == Merge.Open{} : Merge.Slot}:
  Equal.cong(Array<Merge.Slot> & Merge.Slot,Merge.Slot,
    Pair.snd(Array<Merge.Slot>,Merge.Slot),(table,head),(table,Merge.Open{}),
    Equal.trans(Array<Merge.Slot> & Merge.Slot,(table,head),Array.get(Merge.Slot,table,at),(table,Merge.Open{}),
      Equal.sym(Array<Merge.Slot> & Merge.Slot,Array.get(Merge.Slot,table,at),(table,head),read),empty))

def omit(~weight: Merge.Slot -> Nat,+head: Merge.Slot,+rest: Nat,
  same: {head == Merge.Open{} : Merge.Slot},zero: {weight(Merge.Open{}) == 0n : Nat}) ->
  {Nat.add(weight(head),rest) == rest : Nat}:
  Equal.trans(Nat,Nat.add(weight(head),rest),Nat.add(weight(Merge.Open{}),rest),rest,
    Equal.cong(Merge.Slot,Nat,slot => Nat.add(weight(slot),rest),head,Merge.Open{},same),
    Equal.cong(Nat,Nat,n => Nat.add(n,rest),weight(Merge.Open{}),0n,zero))

def count_tail(+n: Nat,+m: Nat,same: {1n+n == 1n+m : Nat}) -> {n == m : Nat}:
  Equal.cong(Nat,Nat,A.predecessor,1n+n,1n+m,same)

def impossible_length(+n: Nat,same: {0n == 1n+n : Nat}) -> Empty:
  A.false_true(Equal.cong(Nat,Bool,n => Nat.is_lt(0n,n),0n,1n+n,same))

def all_open(~weight: Merge.Slot -> Nat,-table: Array<Merge.Slot>,slots: +List<Merge.Slot>,+at: U32,
  reads: Span.Reads(table,at,slots),
  empty: Span.OpenReads(table,at,List.length(&2,Merge.Slot,slots)),
  +zero: {weight(Merge.Open{}) == 0n : Nat}) -> {sum(~weight,slots) == 0n : Nat}:
  match slots:
    case Nil{}: {==}
    case Con{+head,+tail}:
      (read,next) = reads
      (open,more) = empty
      Equal.trans(Nat,sum(~weight,slots),sum(~weight,tail),0n,
        omit(~weight,head,sum(~weight,tail),head_open(table,at,head,read,open),zero),
        all_open(~weight,table,tail,U32.add(at,1),next,more,zero))

def total_open(~weight: Merge.Slot -> Nat,-table: Array<Merge.Slot>,+slots: +List<Merge.Slot>,+at: U32,+count: Nat,
  length: {List.length(&2,Merge.Slot,slots) == count : Nat},
  reads: Span.Reads(table,at,slots),empty: Span.OpenReads(table,at,count),
  zero: {weight(Merge.Open{}) == 0n : Nat}) -> {sum(~weight,slots) == 0n : Nat}:
  +wanted = List.length(&2,Merge.Slot,slots)
  all_open(~weight,table,slots,at,reads,Native.resize_reads(table,at,count,wanted,
    Equal.sym(Nat,wanted,count,length),empty),zero)

def open_zero(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +context: C,pass: Scan.Pass) -> {Scan.observed_slot(~C,~measure,~project,context,pass,Merge.Open{}) == 0n : Nat}:
  match pass:
    case Scan.Pass{_,_,_,_,_,_}: {==}

def read_walk(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +context: C,+pass: Scan.Pass,-table: Array<Merge.Slot>,+n: Nat,+at: U32,+head: Merge.Slot,
  read: {Array.get(Merge.Slot,table,at) == (table,head) : Array<Merge.Slot> & Merge.Slot}) ->
  {Scan.observed_walk(~C,~measure,~project,context,pass,n,at,Array.get(Merge.Slot,table,at)) ==
    Scan.observed_walk(~C,~measure,~project,context,pass,n,at,(table,head)) : Nat}:
  Equal.cong(Array<Merge.Slot> & Merge.Slot,Nat,slot => Scan.observed_walk(~C,~measure,~project,context,pass,n,at,slot),
    Array.get(Merge.Slot,table,at),(table,head),read)

def WalkEquals(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +context: C,+pass: Scan.Pass,-table: Array<Merge.Slot>,+n: Nat,+at: U32,+slots: +List<Merge.Slot>) -> Type:
  {sum(~Scan.observed_slot(~C,~measure,~project,context,pass),slots) ==
    Scan.observed_walk(~C,~measure,~project,context,pass,n,at,Array.get(Merge.Slot,table,at)) : Nat}

def inside_sum(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +context: C,+pass: Scan.Pass,-table: Array<Merge.Slot>,n: Nat,slots: +List<Merge.Slot>,+at: U32,+after: Nat,
  length: {List.length(&2,Merge.Slot,slots) == 1n+Nat.add(n,after) : Nat},
  reads: Span.Reads(table,at,slots),padding: Span.OpenReads(table,Span.advance(1n+n,at),after)) ->
  WalkEquals(~C,~measure,~project,context,pass,table,n,at,slots):
  match n slots:
    case _ Nil{}: Empty.absurd(WalkEquals(~C,~measure,~project,context,pass,table,n,at,slots),
      impossible_length(Nat.add(n,after),length))
    case 0n Con{+head,+tail}:
      (read,rest) = reads
      +wanted = Scan.observed_slot(~C,~measure,~project,context,pass,head)
      +remaining = sum(~Scan.observed_slot(~C,~measure,~project,context,pass),tail)
      -native = Scan.observed_walk(~C,~measure,~project,context,pass,0n,at,Array.get(Merge.Slot,table,at))
      Equal.trans(Nat,Nat.add(wanted,remaining),wanted,native,
        Equal.trans(Nat,Nat.add(wanted,remaining),Nat.add(wanted,0n),wanted,
          Equal.cong(Nat,Nat,x => Nat.add(wanted,x),remaining,0n,
            total_open(~Scan.observed_slot(~C,~measure,~project,context,pass),table,tail,U32.add(at,1),after,
              count_tail(List.length(&2,Merge.Slot,tail),after,length),rest,padding,open_zero(~C,~measure,~project,context,pass))),
          A.add_zero(wanted)),
        Equal.sym(Nat,native,wanted,read_walk(~C,~measure,~project,context,pass,table,0n,at,head,read)))
    case 1n++k Con{+head,+tail}:
      (read,rest) = reads
      +next = U32.add(at,1)
      +wanted = Scan.observed_slot(~C,~measure,~project,context,pass,head)
      +remaining = sum(~Scan.observed_slot(~C,~measure,~project,context,pass),tail)
      -tail_walk = Scan.observed_walk(~C,~measure,~project,context,pass,k,next,Array.get(Merge.Slot,table,next))
      -native = Scan.observed_walk(~C,~measure,~project,context,pass,1n+k,at,Array.get(Merge.Slot,table,at))
      Equal.trans(Nat,Nat.add(wanted,remaining),Nat.add(wanted,tail_walk),native,
        Equal.cong(Nat,Nat,x => Nat.add(wanted,x),remaining,tail_walk,
          inside_sum(~C,~measure,~project,context,pass,table,k,tail,next,after,
            count_tail(List.length(&2,Merge.Slot,tail),1n+Nat.add(k,after),length),rest,padding)),
        Equal.sym(Nat,native,Nat.add(wanted,tail_walk),read_walk(~C,~measure,~project,context,pass,table,1n+k,at,head,read)))

def skip_front(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +context: C,+pass: Scan.Pass,-table: Array<Merge.Slot>,prefix: Nat,slots: +List<Merge.Slot>,+at: U32,+inside: Nat,+after: Nat,
  length: {List.length(&2,Merge.Slot,slots) == Nat.add(prefix,1n+Nat.add(inside,after)) : Nat},
  reads: Span.Reads(table,at,slots),leading: Span.OpenReads(table,at,prefix),
  trailing: Span.OpenReads(table,Span.advance(1n+inside,Span.advance(prefix,at)),after)) ->
  WalkEquals(~C,~measure,~project,context,pass,table,inside,Span.advance(prefix,at),slots):
  match prefix slots:
    case 0n _:
      inside_sum(~C,~measure,~project,context,pass,table,inside,slots,at,after,length,reads,trailing)
    case 1n+k Nil{}:
      Empty.absurd(WalkEquals(~C,~measure,~project,context,pass,table,inside,Span.advance(prefix,at),slots),
        impossible_length(Nat.add(k,1n+Nat.add(inside,after)),length))
    case 1n++k Con{+head,+tail}:
      (read,rest) = reads
      (open,more) = leading
      +finish = Span.advance(prefix,at)
      Equal.trans(Nat,sum(~Scan.observed_slot(~C,~measure,~project,context,pass),slots),
        sum(~Scan.observed_slot(~C,~measure,~project,context,pass),tail),
        Scan.observed_walk(~C,~measure,~project,context,pass,inside,finish,Array.get(Merge.Slot,table,finish)),
        omit(~Scan.observed_slot(~C,~measure,~project,context,pass),head,
          sum(~Scan.observed_slot(~C,~measure,~project,context,pass),tail),head_open(table,at,head,read,open),open_zero(~C,~measure,~project,context,pass)),
        skip_front(~C,~measure,~project,context,pass,table,k,tail,U32.add(at,1),inside,after,
          count_tail(List.length(&2,Merge.Slot,tail),Nat.add(k,1n+Nat.add(inside,after)),length),rest,more,trailing))

def readdress(-table: Array<Merge.Slot>,+at: U32,+wanted: U32,+n: Nat,
  same: {at == wanted : U32}, padding: Span.OpenReads(table,at,n)) -> Span.OpenReads(table,wanted,n):
  %same : Span.OpenReads(table,_,n)
  padding

def exact_count(+depth: Nat,+first: Nat,+inside: Nat,+after: Nat,+last: Nat,
  inner_end: {Nat.add(inside,first) == last : Nat},table_end: {Nat.add(last,after) == Insert.last_slot(depth) : Nat}) ->
  {Nat.add(first,1n+Nat.add(inside,after)) == Bits.word_range(depth) : Nat}:
  +extra = Nat.add(inside,after)
  +bound = Insert.last_slot(depth)
  +capacity = Bits.word_range(depth)
  Equal.trans(Nat,Nat.add(first,1n+extra),1n+Nat.add(first,extra),capacity,A.add_succ(first,extra),
    Equal.trans(Nat,1n+Nat.add(first,extra),1n+bound,capacity,
      Equal.cong(Nat,Nat,n => 1n+n,Nat.add(first,extra),bound,Native.count_terms(first,inside,after,last,bound,inner_end,table_end)),
      Native.predecessor_capacity(capacity,Address.positive_width(depth))))

def finish_covered(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +context: C,+pass: Scan.Pass,-table: Array<Merge.Slot>,+depth: Nat,+first: Nat,+last: Nat,+slots: +List<Merge.Slot>,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},
  +ordered: {Nat.is_le(first,last) == True{} : Bool},+last_ok: {Nat.is_le(last,Insert.last_slot(depth)) == True{} : Bool},
  length: {List.length(&2,Merge.Slot,slots) == Bits.word_range(depth) : Nat},
  reads: Span.Reads(table,0,slots),+evidence: Insert.Invariant(table,Merge.Covered{first,last},0,Bits.word_range(depth))) ->
  {sum(~Scan.observed_slot(~C,~measure,~project,context,pass),slots) ==
    Scan.observed_span(~C,~measure,~project,context,pass,Merge.Covered{first,last},table) : Nat}:
  +capacity = Bits.word_range(depth)
  +bound = Insert.last_slot(depth)
  +inside = Nat.sub(last,first)
  +after = Nat.sub(bound,last)
  +inside_end = Nat.add(inside,first)
  +count = Nat.add(first,1n+Nat.add(inside,after))
  +head_at = Span.advance(first,0)
  +tail_at = Span.advance(1n+last,0)
  +native_at = U32.from_nat(first)
  +within = Address.range_monotone(depth,32n,A.le_step(depth,31n,scope))
  +prefix_limit = A.le_trans(first,last,capacity,ordered,A.le_trans(last,bound,capacity,last_ok,A.sub_le(capacity,1n)))
  +prefix_fit = A.le_left(first,Nat.add(first,0n),first,Equal.sym(Nat,Nat.add(first,0n),first,A.add_zero(first)),A.le_refl(first))
  +end_inside = Equal.trans(Nat,inside_end,Nat.add(first,inside),last,A.add_comm(inside,first),A.sub_partition(last,first,ordered))
  +end_table = A.sub_partition(bound,last,last_ok)
  +exact = exact_count(depth,first,inside,after,last,end_inside,end_table)
  +tail_count = Nat.add(after,1n+last)
  +tail_exact = Native.trailing_width(capacity,last,after,last,{==},end_table,Address.positive_width(depth))
  +tail_fit = A.le_left(capacity,tail_count,capacity,Equal.sym(Nat,tail_count,capacity,tail_exact),A.le_refl(capacity))
  +end_at = Span.advance(1n+inside,head_at)
  +tail_equal = Equal.trans(U32,tail_at,Span.advance(1n+inside_end,0),end_at,
    Equal.cong(Nat,U32,n => Span.advance(1n+n,0),last,inside_end,Equal.sym(Nat,inside_end,last,end_inside)),
    Native.after_interior(first,inside))
  Equal.trans(Nat,sum(~Scan.observed_slot(~C,~measure,~project,context,pass),slots),
    Scan.observed_walk(~C,~measure,~project,context,pass,inside,head_at,Array.get(Merge.Slot,table,head_at)),
    Scan.observed_span(~C,~measure,~project,context,pass,Merge.Covered{first,last},table),
    skip_front(~C,~measure,~project,context,pass,table,first,slots,0,inside,after,
      Equal.trans(Nat,List.length(&2,Merge.Slot,slots),capacity,count,length,Equal.sym(Nat,count,capacity,exact)),
      reads,Native.leading_reads(table,first,0n,first,last,depth,within,prefix_limit,prefix_fit,evidence),
      readdress(table,tail_at,end_at,after,tail_equal,
        Native.trailing_reads(table,after,1n+last,first,last,depth,within,A.le_lt(last,last,A.le_refl(last)),tail_fit,evidence))),
    Equal.cong(U32,Nat,at => Scan.observed_walk(~C,~measure,~project,context,pass,inside,at,Array.get(Merge.Slot,table,at)),
      head_at,native_at,SpanProof.advance_zero(first)))

def from_entries(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +context: C,+pass: Scan.Pass,-table: Array<Merge.Slot>,+depth: Nat,span: Merge.Span,+slots: +List<Merge.Slot>,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+bounded: Span.Within(span,Insert.last_slot(depth)),
  length: {List.length(&2,Merge.Slot,slots) == Bits.word_range(depth) : Nat},
  reads: Span.Reads(table,0,slots),+evidence: Insert.Invariant(table,span,0,Bits.word_range(depth))) ->
  {sum(~Scan.observed_slot(~C,~measure,~project,context,pass),slots) ==
    Scan.observed_span(~C,~measure,~project,context,pass,span,table) : Nat}:
  match span:
    case Merge.NoneUsed{}:
      total_open(~Scan.observed_slot(~C,~measure,~project,context,pass),table,slots,0,Bits.word_range(depth),
        length,reads,Native.all_empty(table,Bits.word_range(depth),0,evidence),open_zero(~C,~measure,~project,context,pass))
    case Merge.Covered{first,last}:
      (ordered,last_ok) = bounded
      finish_covered(~C,~measure,~project,context,pass,table,depth,first,last,slots,scope,ordered,last_ok,length,reads,evidence)

def SpanTotal(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +context: C,+pass: Scan.Pass,-table: Array<Merge.Slot>,+span: Merge.Span) -> Type:
  {Scan.observed_span(~C,~measure,~project,context,pass,span,table) ==
    Mass.total(~Merge.Slot,~Scan.observed_slot(~C,~measure,~project,context,pass),table) : Nat}

def list_total(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +context: C,+pass: Scan.Pass,+tree: U.Tree<Merge.Slot>,+depth: Nat,+span: Merge.Span,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+bounded: Span.Within(span,Insert.last_slot(depth)),
  +evidence: Insert.Invariant(U.build(Merge.Slot,tree),span,0,Bits.word_range(depth)),
  listed: Ordered.OrderedSlots(U.build(Merge.Slot,tree),depth)) ->
  SpanTotal(~C,~measure,~project,context,pass,U.build(Merge.Slot,tree),span):
  (+slots,(same,(length,reads))) = listed
  +list_amount = sum(~Scan.observed_slot(~C,~measure,~project,context,pass),slots)
  +array_list_amount = Order.list_sum(~Merge.Slot,~Scan.observed_slot(~C,~measure,~project,context,pass),
    Array.to_list(~Merge.Slot,U.build(Merge.Slot,tree)))
  +span_amount = Scan.observed_span(~C,~measure,~project,context,pass,span,U.build(Merge.Slot,tree))
  +array_amount = Mass.total(~Merge.Slot,~Scan.observed_slot(~C,~measure,~project,context,pass),U.build(Merge.Slot,tree))
  Equal.trans(Nat,span_amount,list_amount,array_amount,
    Equal.sym(Nat,list_amount,span_amount,
      from_entries(~C,~measure,~project,context,pass,U.build(Merge.Slot,tree),depth,span,slots,scope,bounded,length,reads,evidence)),
    Equal.trans(Nat,list_amount,array_list_amount,array_amount,
      Equal.cong(List<Merge.Slot>,Nat,Order.list_sum(~Merge.Slot,~Scan.observed_slot(~C,~measure,~project,context,pass)),
        Ordered.linear(slots),Array.to_list(~Merge.Slot,U.build(Merge.Slot,tree)),same),
      Order.codec_array_list_total(~Merge.Slot,~Scan.observed_slot(~C,~measure,~project,context,pass),U.build(Merge.Slot,tree))))

def from_snapshot(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +context: C,+pass: Scan.Pass,-table: Array<Merge.Slot>,+depth: Nat,+span: Merge.Span,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+bounded: Span.Within(span,Insert.last_slot(depth)),
  snapshot: U.Snapshot(Merge.Slot,table)) ->
  @+perfect: Addr.AtDepth(Merge.Slot,depth,table) ->
  @+evidence: Insert.Invariant(table,span,0,Bits.word_range(depth)) ->
    SpanTotal(~C,~measure,~project,context,pass,table,span):
  (+tree,same) = snapshot
  %same : @+perfect: Addr.AtDepth(Merge.Slot,depth,_) ->
    @+evidence: Insert.Invariant(_,span,0,Bits.word_range(depth)) ->
      SpanTotal(~C,~measure,~project,context,pass,_,span)
  perfect => evidence => list_total(~C,~measure,~project,context,pass,tree,depth,span,scope,bounded,evidence,
    Ordered.codec_roof_ordered_slots(U.build(Merge.Slot,tree),depth,scope,perfect))

def Laws.codec_roof_span_observes_whole(C,measure,project,context,pass,table,span,depth,scope,perfect,bounded,evidence):
  from_snapshot(~C,~measure,~project,context,pass,table,depth,span,scope,bounded,U.snapshot(Merge.Slot,table))(perfect,evidence)
