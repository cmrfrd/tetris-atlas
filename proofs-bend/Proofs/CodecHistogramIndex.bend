import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecHistogramLaws.bend as Hist
import ./CodecArrayAddress.bend as AP
import ./CodecArrayAddressLaws.bend as Addr
import ./CodecArrayUpdate.bend as U
import ./CodecArrayUpdateLaws.bend as Update
import ./CodecRoofLayout.bend as WordEq
import ./Arithmetic.bend as A
import ./Bits.bend as Bits

import ./CodecHistogramIndexLaws.bend as Laws

def exact_nat(+a: Nat,+b: Nat, yes: {Nat.is_eq(a,b) == True{} : Bool}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 1n++x 1n++y: Equal.cong(Nat,Nat,n => 1n+n,x,y,exact_nat(x,y,yes))
    case 0n 1n+y: Empty.absurd({0n == 1n+y : Nat},A.false_true(yes))
    case 1n+x 0n: Empty.absurd({1n+x == 0n : Nat},A.false_true(yes))

def route_refl(-T: Data,table: Array<T>,+width: U32,+index: U32,+left: Bool) ->
  {Update.same_leaf(T,table,width,index,index,left,left) == True{} : Bool}:
  match table left:
    case ALeaf{_} _: {==}
    case ANode{first,_} True{}:
      +half = U32.shr(width)
      route_refl(T,first,half,index,U32.is_lt(index,U32.shr(half)))
    case ANode{_,second} False{}:
      +half = U32.shr(width)
      +rest = U32.sub(index,half)
      route_refl(T,second,half,rest,U32.is_lt(rest,U32.shr(half)))

def match_nat(+left: Nat,+right: Nat, equal: {left == right : Nat}) ->
  {Nat.is_eq(left,right) == True{} : Bool}:
  Equal.trans(Bool,Nat.is_eq(left,right),Nat.is_eq(left,left),True{},
    Equal.cong(Nat,Bool,n => Nat.is_eq(left,n),right,left,Equal.sym(Nat,left,right,equal)),WordEq.self_equal(left))

def agrees_both(+left: Bool,+right: Bool,
  forward: {left == True{} : Bool} -> {right == True{} : Bool},
  backward: {right == True{} : Bool} -> {left == True{} : Bool}) -> {left == right : Bool}:
  match left right:
    case True{} True{}: {==}
    case False{} False{}: {==}
    case False{} True{}: backward({==})
    case True{} False{}: Equal.sym(Bool,False{},True{},forward({==}))

def match_equal(-T: Data,+tree: U.Tree<T>,+width: U32,+write: U32,+read: U32,
  same: {write == read : U32}) -> {Update.matches(T,U.build(T,tree),width,write,read) == True{} : Bool}:
  +position = Hist.address(width,write)
  +side = Hist.left_of(width,write)
  Equal.trans(Bool,Update.matches(T,U.build(T,tree),width,write,read),Update.matches(T,U.build(T,tree),width,write,write),True{},
    Equal.cong(U32,Bool,r => Update.matches(T,U.build(T,tree),width,write,r),read,write,Equal.sym(U32,write,read,same)),
    route_refl(T,U.build(T,tree),width,position,side))

def numeric_match(-T: Data,+tree: U.Tree<T>,+depth: Nat,+write: U32,+read: U32,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},
  write_fit: {Nat.is_lt(U32.to_nat(write),Bits.word_range(depth)) == True{} : Bool},
  read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  +shape: Addr.AtDepth(T,depth,U.build(T,tree))) ->
  {Update.matches(T,U.build(T,tree),Update.extent(T,U.build(T,tree)),write,read) == Nat.is_eq(U32.to_nat(write),U32.to_nat(read)) : Bool}:
  +width = Addr.width(depth)
  +before = Update.extent(T,U.build(T,tree))
  +test = Update.matches(T,U.build(T,tree),width,write,read)
  +w = U32.to_nat(write)
  +r = U32.to_nat(read)
  Equal.trans(Bool,Update.matches(T,U.build(T,tree),before,write,read),test,Nat.is_eq(w,r),
    Equal.cong(U32,Bool,n => Update.matches(T,U.build(T,tree),n,write,read),before,width,
      Addr.codec_array_depth_width(T,depth,U.build(T,tree),shape)),
    agrees_both(test,Nat.is_eq(w,r),
      found => match_nat(w,r,Addr.codec_array_same_leaf_indices(T,depth,U.build(T,tree),write,read,scope,write_fit,read_fit,shape,found)),
      found => match_equal(T,tree,width,write,read,WordEq.native_value_injective(write,read,exact_nat(w,r,found)))))

def project_effect(~T: Data, ~add: T -> T -> T, -table: Array<T>, -after: Array<T>, +write: U32,+read: U32,+value: T,
  effect: Update.Effect(~T,~add,table,after,write,read,value),
  same: {Update.matches(T,table,Update.extent(T,table),write,read) == Nat.is_eq(U32.to_nat(write),U32.to_nat(read)) : Bool}) ->
  Laws.NumericEffect(~T,~add,table,after,write,read,value):
  (+old,(prior,shown,_)) = effect
  -physical = Update.matches(T,table,Update.extent(T,table),write,read)
  +numeric = Nat.is_eq(U32.to_nat(write),U32.to_nat(read))
  (old,(prior,
    Equal.trans(Array<T> & T,Array.get(T,after,read),
      (after,Bool.pick(T,physical,add(old,value),old)),(after,Bool.pick(T,numeric,add(old,value),old)),shown,
      Equal.cong(Bool,Array<T> & T,at => (after,Bool.pick(T,at,add(old,value),old)),physical,numeric,same))))

def deposit_view(~T: Data,~add: T -> T -> T,
  -table: Array<T>,+depth: Nat,+write: U32,+read: U32,+value: T,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},
  write_fit: {Nat.is_lt(U32.to_nat(write),Bits.word_range(depth)) == True{} : Bool},
  read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  shape: Addr.AtDepth(T,depth,table), saved: U.Snapshot(T,table)) ->
  Laws.NumericEffect(~T,~add,table,Sweep.add_mass(~T,~add,write,value,table),write,read,value):
  (+tree,+same) = saved
  %same : Laws.NumericEffect(~T,~add,_,Sweep.add_mass(~T,~add,write,value,_),write,read,value)
  project_effect(~T,~add,U.build(T,tree),Sweep.add_mass(~T,~add,write,value,U.build(T,tree)),write,read,value,
    Update.codec_array_deposit_read_exact(~T,~add,U.build(T,tree),write,read,value),
    numeric_match(T,tree,depth,write,read,scope,write_fit,read_fit,AP.transport_depth(T,depth,U.build(T,tree),table,same,shape)))

def Laws.codec_histogram_deposit_at_index(T,add,table,depth,write,read,value,scope,write_fit,read_fit,shape):
  deposit_view(~T,~add,table,depth,write,read,value,scope,write_fit,read_fit,shape,U.snapshot(T,table))

def set_view(~T: Data,-table: Array<T>,+depth: Nat,+write: U32,+read: U32,+value: T,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},
  write_fit: {Nat.is_lt(U32.to_nat(write),Bits.word_range(depth)) == True{} : Bool},
  read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  shape: Addr.AtDepth(T,depth,table), saved: U.Snapshot(T,table)) ->
  Laws.NumericEffect(~T,~(_ => new => new),table,Array.set(T,table,write,value),write,read,value):
  (+tree,+same) = saved
  %same : Laws.NumericEffect(~T,~(_ => new => new),_,Array.set(T,_,write,value),write,read,value)
  project_effect(~T,~(_ => new => new),U.build(T,tree),Array.set(T,U.build(T,tree),write,value),write,read,value,
    Update.codec_array_set_read_exact(~T,U.build(T,tree),write,read,value),
    numeric_match(T,tree,depth,write,read,scope,write_fit,read_fit,AP.transport_depth(T,depth,U.build(T,tree),table,same,shape)))

def Laws.codec_histogram_set_at_index(T,table,depth,write,read,value,scope,write_fit,read_fit,shape):
  set_view(~T,table,depth,write,read,value,scope,write_fit,read_fit,shape,U.snapshot(T,table))
