import Base
import ./Arithmetic.bend as A
import ./CodecArrayMassLaws.bend as Mass
import ./CodecArrayMass.bend as MassProof
import ./CodecArrayUpdate.bend as U
import ./Bits.bend as Bits
import ./CodecArrayAddress.bend as AddressProof
import ./CodecArrayAddressLaws.bend as Addr
import ./CodecArrayUpdateLaws.bend as Update
import ./CodecHistogramLaws.bend as Hist
import ./CodecArrayOrderLaws.bend as Laws

def values(~T: Data,forest: +List<U.Tree<T>>) -> List<T>:
  match forest:
    case Nil{}: []
    case Con{tree,rest}: Array.to_list.go(~T,U.build(T,tree),values(~T,rest))

def tree_total(~T: Data,~weight: T -> Nat,+tree: U.Tree<T>,+tail: +List<U.Tree<T>>) ->
  {Laws.list_sum(~T,~weight,values(~T,Con{tree,tail})) ==
    Nat.add(Mass.total(~T,~weight,U.build(T,tree)),Laws.list_sum(~T,~weight,values(~T,tail))) : Nat}:
  match tree:
    case U.Tip{_}: {==}
    case U.Fork{+left,+right}:
      +lo = Mass.total(~T,~weight,U.build(T,left))
      +hi = Mass.total(~T,~weight,U.build(T,right))
      +rest = Laws.list_sum(~T,~weight,values(~T,tail))
      +second = Laws.list_sum(~T,~weight,values(~T,Con{right,tail}))
      Equal.trans(Nat,Laws.list_sum(~T,~weight,values(~T,Con{left,Con{right,tail}})),
        Nat.add(lo,second),Nat.add(Nat.add(lo,hi),rest),
        tree_total(~T,~weight,left,Con{right,tail}),
        Equal.trans(Nat,Nat.add(lo,second),Nat.add(lo,Nat.add(hi,rest)),Nat.add(Nat.add(lo,hi),rest),
          Equal.cong(Nat,Nat,x => Nat.add(lo,x),second,Nat.add(hi,rest),tree_total(~T,~weight,right,tail)),
          Equal.sym(Nat,Nat.add(Nat.add(lo,hi),rest),Nat.add(lo,Nat.add(hi,rest)),A.add_assoc(lo,hi,rest))))

def on_snapshot(~T: Data,~weight: T -> Nat,-table: Array<T>,snapshot: U.Snapshot(T,table)) ->
  {Laws.list_sum(~T,~weight,Array.to_list(~T,table)) == Mass.total(~T,~weight,table) : Nat}:
  (+tree,same) = snapshot
  %same : {Laws.list_sum(~T,~weight,Array.to_list(~T,_)) == Mass.total(~T,~weight,_) : Nat}
  +total = Mass.total(~T,~weight,U.build(T,tree))
  Equal.trans(Nat,Laws.list_sum(~T,~weight,values(~T,[tree])),Nat.add(total,0n),total,
    tree_total(~T,~weight,tree,[]),A.add_zero(total))

def Laws.codec_array_list_total(T,weight,table):
  on_snapshot(~T,~weight,table,U.snapshot(T,table))

def double_sum(+value: Nat) -> {Nat.add(value,value) == Nat.double(value) : Nat}:
  match value:
    case 0n: {==}
    case 1n++k:
      Equal.trans(Nat,1n+Nat.add(k,1n+k),2n+Nat.add(k,k),2n+Nat.double(k),
        Equal.cong(Nat,Nat,n => 1n+n,Nat.add(k,1n+k),1n+Nat.add(k,k),A.add_succ(k,k)),
        Equal.cong(Nat,Nat,n => 2n+n,Nat.add(k,k),Nat.double(k),double_sum(k)))

def skip(~T: Data,+depth: Nat,+tree: U.Tree<T>,+tail: +List<U.Tree<T>>,+index: Nat,
  perfect: Addr.AtDepth(T,depth,U.build(T,tree))) ->
  {List.get(&1,T,values(~T,Con{tree,tail}),Nat.add(Bits.word_range(depth),index)) ==
    List.get(&1,T,values(~T,tail),index) : Maybe<&1,T>}:
  match depth tree:
    case 0n U.Tip{_}: {==}
    case 0n U.Fork{_,_}: Empty.absurd(
      {List.get(&1,T,values(~T,Con{tree,tail}),Nat.add(Bits.word_range(depth),index)) ==
        List.get(&1,T,values(~T,tail),index) : Maybe<&1,T>},perfect)
    case 1n+k U.Tip{_}: Empty.absurd(
      {List.get(&1,T,values(~T,Con{tree,tail}),Nat.add(Bits.word_range(depth),index)) ==
        List.get(&1,T,values(~T,tail),index) : Maybe<&1,T>},perfect)
    case 1n++k U.Fork{+left,+right}:
      (lo,hi) = perfect
      +half = Bits.word_range(k)
      +both = Nat.add(Nat.double(half),index)
      +nested = Nat.add(half,Nat.add(half,index))
      +skip_left = Nat.add(half,index)
      +address = Equal.trans(Nat,nested,Nat.add(Nat.add(half,half),index),both,
        Equal.sym(Nat,Nat.add(Nat.add(half,half),index),nested,A.add_assoc(half,half,index)),
        Equal.cong(Nat,Nat,n => Nat.add(n,index),Nat.add(half,half),Nat.double(half),double_sum(half)))
      Equal.trans(Maybe<&1,T>,
        List.get(&1,T,values(~T,Con{left,Con{right,tail}}),both),
        List.get(&1,T,values(~T,Con{left,Con{right,tail}}),nested),
        List.get(&1,T,values(~T,tail),index),
        Equal.cong(Nat,Maybe<&1,T>,n => List.get(&1,T,values(~T,Con{left,Con{right,tail}}),n),
          both,nested,Equal.sym(Nat,nested,both,address)),
        Equal.trans(Maybe<&1,T>,
          List.get(&1,T,values(~T,Con{left,Con{right,tail}}),nested),
          List.get(&1,T,values(~T,Con{right,tail}),skip_left),
          List.get(&1,T,values(~T,tail),index),
          skip(~T,k,left,Con{right,tail},skip_left,lo),
          skip(~T,k,right,tail,index,hi)))

def routed(~T: Data,+depth: Nat,+tree: U.Tree<T>,+tail: +List<U.Tree<T>>,
  +width: U32,+index: U32,side: Bool,perfect: Addr.AtDepth(T,depth,U.build(T,tree))) ->
  {List.get(&1,T,values(~T,Con{tree,tail}),Addr.chosen(depth,width,index,side)) ==
    Some{Update.value_at(T,U.build(T,tree),width,index,side)} : Maybe<&1,T>}:
  match depth tree side:
    case 0n U.Tip{_} _: {==}
    case 0n U.Fork{_,_} _: Empty.absurd(
      {List.get(&1,T,values(~T,Con{tree,tail}),Addr.chosen(depth,width,index,side)) ==
        Some{Update.value_at(T,U.build(T,tree),width,index,side)} : Maybe<&1,T>},perfect)
    case 1n+k U.Tip{_} _: Empty.absurd(
      {List.get(&1,T,values(~T,Con{tree,tail}),Addr.chosen(depth,width,index,side)) ==
        Some{Update.value_at(T,U.build(T,tree),width,index,side)} : Maybe<&1,T>},perfect)
    case 1n++k U.Fork{left,right} True{}:
      (lo,_) = perfect
      +half = U32.shr(width)
      routed(~T,k,left,Con{right,tail},half,index,U32.is_lt(index,U32.shr(half)),lo)
    case 1n++k U.Fork{left,right} False{}:
      (lo,hi) = perfect
      +half = U32.shr(width)
      +rest = U32.sub(index,half)
      +next = U32.is_lt(rest,U32.shr(half))
      +at = Addr.chosen(k,half,rest,next)
      Equal.trans(Maybe<&1,T>,
        List.get(&1,T,values(~T,Con{left,Con{right,tail}}),Nat.add(Bits.word_range(k),at)),
        List.get(&1,T,values(~T,Con{right,tail}),at),
        Some{Update.value_at(T,U.build(T,right),half,rest,next)},
        skip(~T,k,left,Con{right,tail},at,lo),routed(~T,k,right,tail,half,rest,next,hi))

def in_order_tree(~T: Data,+tree: U.Tree<T>,+depth: Nat,+index: U32,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},
  in_range: {Nat.is_lt(U32.to_nat(index),Bits.word_range(depth)) == True{} : Bool},
  +perfect: Addr.AtDepth(T,depth,U.build(T,tree)),
  native: U.ReadAt(T,U.build(T,tree),Addr.width(depth),index)) -> Laws.InOrder(T,U.build(T,tree),index):
  (+value,(read,model)) = native
  +width = Addr.width(depth)
  +at = Hist.address(width,index)
  +side = Hist.left_of(width,index)
  +natural = U32.to_nat(index)
  +route = Addr.native_route(depth,index)
  +routed_value = Update.value_at(T,U.build(T,tree),width,at,side)
  (value,(read,
    Equal.trans(Maybe<&1,T>,List.get(&1,T,values(~T,[tree]),natural),Some{routed_value},Some{value},
      Equal.trans(Maybe<&1,T>,List.get(&1,T,values(~T,[tree]),natural),List.get(&1,T,values(~T,[tree]),route),Some{routed_value},
        Equal.cong(Nat,Maybe<&1,T>,n => List.get(&1,T,values(~T,[tree]),n),natural,route,
          Equal.sym(Nat,route,natural,Addr.codec_array_position_exact(depth,index,scope,in_range))),
        routed(~T,depth,tree,[],width,at,side,perfect)),
      Equal.cong(T,Maybe<&1,T>,x => Some{x},routed_value,value,model))))

def sized_tree_read(~T: Data,+tree: U.Tree<T>,+depth: Nat,+index: U32,
  perfect: Addr.AtDepth(T,depth,U.build(T,tree))) -> U.ReadAt(T,U.build(T,tree),Addr.width(depth),index):
  +extent = Update.extent(T,U.build(T,tree))
  +width = Addr.width(depth)
  U.native_read_at_known_size(T,U.build(T,tree),width,index,
    Equal.trans(Array<T> & U32,Array.size(T,U.build(T,tree)),(U.build(T,tree),extent),(U.build(T,tree),width),U.size_matches(T,U.build(T,tree)),
      Equal.cong(U32,Array<T> & U32, n => (U.build(T,tree),n),extent,width,Addr.codec_array_depth_width(T,depth,U.build(T,tree),perfect))))

def enumerate_snapshot(~T: Data,-table: Array<T>,+depth: Nat,+index: U32,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},
  in_range: {Nat.is_lt(U32.to_nat(index),Bits.word_range(depth)) == True{} : Bool},
  snapshot: U.Snapshot(T,table)) -> @+perfect: Addr.AtDepth(T,depth,table) -> Laws.InOrder(T,table,index):
  (+tree,same) = snapshot
  %same : @+perfect: Addr.AtDepth(T,depth,_) -> Laws.InOrder(T,_,index)
  perfect => in_order_tree(~T,tree,depth,index,scope,in_range,perfect,sized_tree_read(~T,tree,depth,index,perfect))

def Laws.codec_array_read_in_order(T,table,depth,index,scope,in_range,perfect):
  enumerate_snapshot(~T,table,depth,index,scope,in_range,U.snapshot(T,table))(perfect)

def list_ones(~T: Data,items: List<T>) ->
  {List.length(&1,T,items) == Laws.list_sum(~T,~(_ => 1n),items) : Nat}:
  match items:
    case Nil{}: {==}
    case Con{_,tail}:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&1,T,tail),Laws.list_sum(~T,~(_ => 1n),tail),list_ones(~T,tail))

def tree_ones(~T: Data,+depth: Nat,+tree: U.Tree<T>,perfect: Addr.AtDepth(T,depth,U.build(T,tree))) ->
  {Mass.total(~T,~(_ => 1n),U.build(T,tree)) == Bits.word_range(depth) : Nat}:
  match depth tree:
    case 0n U.Tip{_}: {==}
    case 0n U.Fork{_,_}: Empty.absurd({Mass.total(~T,~(_ => 1n),U.build(T,tree)) == 1n : Nat},perfect)
    case 1n+k U.Tip{_}: Empty.absurd({1n == Bits.word_range(1n+k) : Nat},perfect)
    case 1n++k U.Fork{left,right}:
      (lo,hi) = perfect
      +a = Mass.total(~T,~(_ => 1n),U.build(T,left))
      +b = Mass.total(~T,~(_ => 1n),U.build(T,right))
      +half = Bits.word_range(k)
      Equal.trans(Nat,Nat.add(a,b),Nat.add(half,b),Bits.word_range(1n+k),
        Equal.cong(Nat,Nat,n => Nat.add(n,b),a,half,tree_ones(~T,k,left,lo)),
        Equal.trans(Nat,Nat.add(half,b),Nat.add(half,half),Bits.word_range(1n+k),
          Equal.cong(Nat,Nat,n => Nat.add(half,n),b,half,tree_ones(~T,k,right,hi)),double_sum(half)))

def length_snapshot(~T: Data,-table: Array<T>,+depth: Nat,snapshot: U.Snapshot(T,table)) ->
  @+perfect: Addr.AtDepth(T,depth,table) -> {List.length(&1,T,Array.to_list(~T,table)) == Bits.word_range(depth) : Nat}:
  (+tree,same) = snapshot
  %same : @+perfect: Addr.AtDepth(T,depth,_) -> {List.length(&1,T,Array.to_list(~T,_)) == Bits.word_range(depth) : Nat}
  perfect =>
    Equal.trans(Nat,List.length(&1,T,values(~T,[tree])),Laws.list_sum(~T,~(_ => 1n),values(~T,[tree])),Bits.word_range(depth),
      list_ones(~T,values(~T,[tree])),
      Equal.trans(Nat,Laws.list_sum(~T,~(_ => 1n),values(~T,[tree])),
        Mass.total(~T,~(_ => 1n),U.build(T,tree)),Bits.word_range(depth),
        Laws.codec_array_list_total(~T,~(_ => 1n),U.build(T,tree)),tree_ones(~T,depth,tree,perfect)))

def Laws.codec_array_list_length(T,table,depth,perfect):
  length_snapshot(~T,table,depth,U.snapshot(T,table))(perfect)
