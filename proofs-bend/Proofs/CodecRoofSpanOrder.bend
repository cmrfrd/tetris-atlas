import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayAddress.bend as Address
import ./CodecArrayAddressLaws.bend as Addr
import ./CodecArrayOrder.bend as ArrayOrder
import ./CodecArrayOrderLaws.bend as Order
import ./CodecArrayUpdate.bend as U
import ./CodecRoofSpanLaws.bend as Span
import ./CodecRoofSpanInsert.bend as Insert
import ./CodecRoofSpanScan.bend as Scan
import ./CodecRoofSpanOrderLaws.bend as Laws

def Copy(-slots: List<Merge.Slot>) -> Type:
  Sigma<&1,&1,+List<Merge.Slot>,entries => {Laws.linear(entries) == slots : List<Merge.Slot>}>

def copy_head(+head: Merge.Slot,-tail: List<Merge.Slot>,copy: Copy(tail)) -> Copy(Con{head,tail}):
  (+rest,same) = copy
  (Con{head,rest},Equal.cong(List<Merge.Slot>,List<Merge.Slot>,xs => Con{head,xs},Laws.linear(rest),tail,same))

def copy(slots: List<Merge.Slot>) -> Copy(slots):
  match slots:
    case Nil{}: ([],{==})
    case Con{head,tail}: copy_head(head,tail,copy(tail))

def linear_length(+entries: +List<Merge.Slot>) ->
  {List.length(&2,Merge.Slot,entries) == List.length(&1,Merge.Slot,Laws.linear(entries)) : Nat}:
  match entries:
    case Nil{}: {==}
    case Con{_,tail}:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,Merge.Slot,tail),List.length(&1,Merge.Slot,Laws.linear(tail)),linear_length(tail))

def drop(+entries: +List<Merge.Slot>,offset: Nat) -> +List<Merge.Slot>:
  List.drop(&2,Merge.Slot,entries,offset)

def tail(entries: +List<Merge.Slot>) -> +List<Merge.Slot>:
  match entries:
    case Nil{}: []
    case Con{_,rest}: rest

def drop_zero(entries: +List<Merge.Slot>) -> {drop(entries,0n) == entries : +List<Merge.Slot>}:
  match entries:
    case Nil{}: {==}
    case Con{_,_}: {==}

def drop_next(offset: Nat,+entries: +List<Merge.Slot>) ->
  {drop(entries,1n+offset) == tail(drop(entries,offset)) : +List<Merge.Slot>}:
  match offset entries:
    case 0n Nil{}: {==}
    case 0n Con{_,rest}: drop_zero(rest)
    case 1n+k Nil{}: {==}
    case 1n+k Con{_,rest}: drop_next(k,rest)

def list_get(+entries: +List<Merge.Slot>,index: Nat) -> Maybe<&1,Merge.Slot>:
  List.get(&1,Merge.Slot,Laws.linear(entries),index)

def at_drop(offset: Nat,+entries: +List<Merge.Slot>) ->
  {list_get(entries,offset) == list_get(drop(entries,offset),0n) : Maybe<&1,Merge.Slot>}:
  match offset entries:
    case 0n Nil{}: {==}
    case 0n Con{_,_}: {==}
    case 1n+k Nil{}: {==}
    case 1n+k Con{_,rest}: at_drop(k,rest)

def listed(+all: +List<Merge.Slot>,+offset: Nat,+head: Merge.Slot,+rest: +List<Merge.Slot>,
  picked: {drop(all,offset) == Con{head,rest} : +List<Merge.Slot>}) ->
  {list_get(all,offset) == Some{head} : Maybe<&1,Merge.Slot>}:
  Equal.trans(Maybe<&1,Merge.Slot>,list_get(all,offset),list_get(drop(all,offset),0n),Some{head},
    at_drop(offset,all),Equal.cong(+List<Merge.Slot>,Maybe<&1,Merge.Slot>,xs => list_get(xs,0n),drop(all,offset),Con{head,rest},picked))

def read_of_slot(-table: Array<Merge.Slot>,+at: U32,+head: Merge.Slot,
  wanted: {List.get(&1,Merge.Slot,Array.to_list(~Merge.Slot,table),U32.to_nat(at)) == Some{head} : Maybe<&1,Merge.Slot>},
  actual: Order.InOrder(Merge.Slot,table,at)) ->
  {Array.get(Merge.Slot,table,at) == (table,head) : Array<Merge.Slot> & Merge.Slot}:
  (+found,(read,position)) = actual
  -lookup = List.get(&1,Merge.Slot,Array.to_list(~Merge.Slot,table),U32.to_nat(at))
  +same = Equal.trans(Maybe<&1,Merge.Slot>,Some{found},lookup,Some{head},
    Equal.sym(Maybe<&1,Merge.Slot>,lookup,Some{found},position),wanted)
  Equal.trans(Array<Merge.Slot> & Merge.Slot,Array.get(Merge.Slot,table,at),(table,found),(table,head),read,
    Equal.cong(Maybe<&1,Merge.Slot>,Array<Merge.Slot> & Merge.Slot,
      x => (table,Maybe.default(&1,Merge.Slot,x,Merge.Open{})),Some{found},Some{head},same))

def next_reads(-table: Array<Merge.Slot>,+offset: Nat,+entries: +List<Merge.Slot>,
  reads: Span.Reads(table,Span.advance(1n+offset,0),entries)) ->
  Span.Reads(table,U32.add(Span.advance(offset,0),1),entries):
  %Insert.advance_one(offset,0) : Span.Reads(table,_,entries)
  reads

def at_position(+tree: U.Tree<Merge.Slot>,+depth: Nat,+offset: Nat,+head: Merge.Slot,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+perfect: Addr.AtDepth(Merge.Slot,depth,U.build(Merge.Slot,tree)),
  +fits: {Nat.is_le(1n+offset,Bits.word_range(depth)) == True{} : Bool},
  expected: {List.get(&1,Merge.Slot,Array.to_list(~Merge.Slot,U.build(Merge.Slot,tree)),offset) ==
    Some{head} : Maybe<&1,Merge.Slot>}) ->
  {Array.get(Merge.Slot,U.build(Merge.Slot,tree),Span.advance(offset,0)) == (U.build(Merge.Slot,tree),head) : Array<Merge.Slot> & Merge.Slot}:
  +limit = Bits.word_range(depth)
  +at = Span.advance(offset,0)
  +index = U32.to_nat(at)
  +same = Scan.read_index(offset,A.le_trans(1n+offset,limit,Bits.word_range(32n),fits,Address.range_monotone(depth,32n,A.le_step(depth,31n,scope))))
  +within = Equal.trans(Bool,Nat.is_lt(index,limit),Nat.is_lt(offset,limit),True{},
    Equal.cong(Nat,Bool,n => Nat.is_lt(n,limit),index,offset,same),Address.successor_le_lt(offset,limit,fits))
  read_of_slot(U.build(Merge.Slot,tree),at,head,
    Equal.trans(Maybe<&1,Merge.Slot>,
      List.get(&1,Merge.Slot,Array.to_list(~Merge.Slot,U.build(Merge.Slot,tree)),index),
      List.get(&1,Merge.Slot,Array.to_list(~Merge.Slot,U.build(Merge.Slot,tree)),offset),Some{head},
      Equal.cong(Nat,Maybe<&1,Merge.Slot>,n => List.get(&1,Merge.Slot,Array.to_list(~Merge.Slot,U.build(Merge.Slot,tree)),n),index,offset,same),
      expected),
    Order.codec_array_read_in_order(~Merge.Slot,U.build(Merge.Slot,tree),depth,at,scope,within,perfect))

def ordered_reads(+tree: U.Tree<Merge.Slot>,+depth: Nat,+entries: +List<Merge.Slot>,rest: +List<Merge.Slot>,+offset: Nat,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+perfect: Addr.AtDepth(Merge.Slot,depth,U.build(Merge.Slot,tree)),
  +listing: {Laws.linear(entries) == Array.to_list(~Merge.Slot,U.build(Merge.Slot,tree)) : List<Merge.Slot>},
  +dropped: {drop(entries,offset) == rest : +List<Merge.Slot>},
  +fits: {Nat.is_le(Nat.add(List.length(&2,Merge.Slot,rest),offset),Bits.word_range(depth)) == True{} : Bool}) ->
  Span.Reads(U.build(Merge.Slot,tree),Span.advance(offset,0),rest):
  match rest:
    case Nil{}: Unit{}
    case Con{+head,+tail_slots}:
      +count = List.length(&2,Merge.Slot,tail_slots)
      +limit = Bits.word_range(depth)
      +lookup = listed(entries,offset,head,tail_slots,dropped)
      (at_position(tree,depth,offset,head,scope,perfect,Insert.head_in_range(count,offset,limit,fits),
         Equal.trans(Maybe<&1,Merge.Slot>,List.get(&1,Merge.Slot,Array.to_list(~Merge.Slot,U.build(Merge.Slot,tree)),offset),
           list_get(entries,offset),Some{head},
           Equal.cong(List<Merge.Slot>,Maybe<&1,Merge.Slot>,xs => List.get(&1,Merge.Slot,xs,offset),
             Array.to_list(~Merge.Slot,U.build(Merge.Slot,tree)),Laws.linear(entries),
             Equal.sym(List<Merge.Slot>,Laws.linear(entries),Array.to_list(~Merge.Slot,U.build(Merge.Slot,tree)),listing)),
           lookup)),
        next_reads(U.build(Merge.Slot,tree),offset,tail_slots,
          ordered_reads(tree,depth,entries,tail_slots,1n+offset,scope,perfect,listing,
            Equal.trans(+List<Merge.Slot>,drop(entries,1n+offset),tail(drop(entries,offset)),tail_slots,
              drop_next(offset,entries),
              Equal.cong(+List<Merge.Slot>,+List<Merge.Slot>,tail,drop(entries,offset),Con{head,tail_slots},dropped)),
            Insert.tail_in_range(count,offset,limit,fits))))

def ready(+tree: U.Tree<Merge.Slot>,+depth: Nat,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+perfect: Addr.AtDepth(Merge.Slot,depth,U.build(Merge.Slot,tree)),
  copy: Copy(Array.to_list(~Merge.Slot,U.build(Merge.Slot,tree)))) -> Laws.OrderedSlots(U.build(Merge.Slot,tree),depth):
  (+entries,+listing) = copy
  +count = List.length(&2,Merge.Slot,entries)
  +capacity = Bits.word_range(depth)
  +length = Equal.trans(Nat,count,List.length(&1,Merge.Slot,Array.to_list(~Merge.Slot,U.build(Merge.Slot,tree))),capacity,
    Equal.trans(Nat,count,List.length(&1,Merge.Slot,Laws.linear(entries)),
      List.length(&1,Merge.Slot,Array.to_list(~Merge.Slot,U.build(Merge.Slot,tree))),
      linear_length(entries),Equal.cong(List<Merge.Slot>,Nat,xs => List.length(&1,Merge.Slot,xs),
        Laws.linear(entries),Array.to_list(~Merge.Slot,U.build(Merge.Slot,tree)),listing)),
    Order.codec_array_list_length(~Merge.Slot,U.build(Merge.Slot,tree),depth,perfect))
  +fits = A.le_left(capacity,Nat.add(count,0n),capacity,
    Equal.sym(Nat,Nat.add(count,0n),capacity,
      Equal.trans(Nat,Nat.add(count,0n),count,capacity,A.add_zero(count),length)),A.le_refl(capacity))
  (entries,(listing,(length,
    ordered_reads(tree,depth,entries,entries,0n,scope,perfect,listing,drop_zero(entries),fits))))

def with_snapshot(-table: Array<Merge.Slot>,+depth: Nat,+scope: {Nat.is_le(depth,31n) == True{} : Bool},
  snapshot: U.Snapshot(Merge.Slot,table)) ->
  @+perfect: Addr.AtDepth(Merge.Slot,depth,table) -> Laws.OrderedSlots(table,depth):
  (+tree,same) = snapshot
  %same : @+perfect: Addr.AtDepth(Merge.Slot,depth,_) -> Laws.OrderedSlots(_,depth)
  perfect => ready(tree,depth,scope,perfect,copy(Array.to_list(~Merge.Slot,U.build(Merge.Slot,tree))))

def Laws.codec_roof_ordered_slots(table,depth,scope,perfect):
  with_snapshot(table,depth,scope,U.snapshot(Merge.Slot,table))(perfect)
