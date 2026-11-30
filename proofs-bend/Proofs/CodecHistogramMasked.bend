import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecHistogramLaws.bend as Hist
import ./CodecHistogramIndex.bend as Index
import ./CodecArrayAddress.bend as AddrProof
import ./CodecArrayAddressLaws.bend as Address
import ./CodecArrayUpdate.bend as U
import ./CodecArrayUpdateLaws.bend as Update
import ./CodecRoofLayout.bend as WordEq
import ./Bits.bend as Bits
import ./CodecHistogramMaskedLaws.bend as Laws

def masked_position(+depth: Nat,+raw: U32,
  exact: {Address.native_route(depth,raw) == U32.to_nat(Hist.address(Address.width(depth),raw)) : Nat} &
    {Nat.is_lt(U32.to_nat(Hist.address(Address.width(depth),raw)),Bits.word_range(depth)) == True{} : Bool}) ->
  {Address.native_route(depth,raw) == U32.to_nat(Hist.address(Address.width(depth),raw)) : Nat}:
  (position,_) = exact
  position

def numeric_hit(-T: Data,+tree: U.Tree<T>,+depth: Nat,+write: U32,+read: U32,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},
  valid: Address.AtDepth(T,depth,U.build(T,tree)),
  yes: {Update.matches(T,U.build(T,tree),Address.width(depth),write,read) == True{} : Bool}) ->
  {Laws.same_address(depth,write,read) == True{} : Bool}:
  +width = Address.width(depth)
  +x = U32.to_nat(Hist.address(width,write))
  +y = U32.to_nat(Hist.address(width,read))
  +a = Address.native_route(depth,write)
  +b = Address.native_route(depth,read)
  +left = masked_position(depth,write,Address.codec_array_masked_position_exact(depth,write,scope))
  +right = masked_position(depth,read,Address.codec_array_masked_position_exact(depth,read,scope))
  Index.match_nat(x,y,Equal.trans(Nat,x,a,y,Equal.sym(Nat,a,x,left),
    Equal.trans(Nat,a,b,y,
      AddrProof.same_leaf_gives_position(T,depth,U.build(T,tree),width,Hist.address(width,write),Hist.address(width,read),
        Hist.left_of(width,write),Hist.left_of(width,read),valid,yes),right)))

def masked_hit(-T: Data,+tree: U.Tree<T>,+width: U32,+write: U32,+read: U32,
  same: {Hist.address(width,write) == Hist.address(width,read) : U32}) ->
  {Update.matches(T,U.build(T,tree),width,write,read) == True{} : Bool}:
  +left = Hist.address(width,write)
  +right = Hist.address(width,read)
  +half = U32.shr(width)
  +side = U32.is_lt(left,half)
  Equal.trans(Bool,Update.matches(T,U.build(T,tree),width,write,read),
    Update.same_leaf(T,U.build(T,tree),width,left,left,side,side),True{},
    Equal.cong(U32,Bool,at => Update.same_leaf(T,U.build(T,tree),width,left,at,side,U32.is_lt(at,half)),
      right,left,Equal.sym(U32,left,right,same)),
    Index.route_refl(T,U.build(T,tree),width,left,side))

def match_masked(-T: Data,+tree: U.Tree<T>,+depth: Nat,+write: U32,+read: U32,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},+valid: Address.AtDepth(T,depth,U.build(T,tree))) ->
  {Update.matches(T,U.build(T,tree),Update.extent(T,U.build(T,tree)),write,read) == Laws.same_address(depth,write,read) : Bool}:
  +width = Address.width(depth)
  +before = Update.extent(T,U.build(T,tree))
  +left = Hist.address(width,write)
  +right = Hist.address(width,read)
  +test = Update.matches(T,U.build(T,tree),width,write,read)
  +reference = Laws.same_address(depth,write,read)
  Equal.trans(Bool,Update.matches(T,U.build(T,tree),before,write,read),test,reference,
    Equal.cong(U32,Bool,n => Update.matches(T,U.build(T,tree),n,write,read),before,width,
      Address.codec_array_depth_width(T,depth,U.build(T,tree),valid)),
    Index.agrees_both(test,reference,
      yes => numeric_hit(T,tree,depth,write,read,scope,valid,yes),
      yes => masked_hit(T,tree,width,write,read,
        WordEq.native_value_injective(left,right,Index.exact_nat(U32.to_nat(left),U32.to_nat(right),yes)))))

def observe(~T: Data,~add: T -> T -> T,+depth: Nat,-table: Array<T>,-after: Array<T>,
  +write: U32,+read: U32,+value: T,effect: Update.Effect(~T,~add,table,after,write,read,value),
  same: {Update.matches(T,table,Update.extent(T,table),write,read) == Laws.same_address(depth,write,read) : Bool}) ->
  Laws.MaskedEffect(~T,~add,depth,table,after,write,read,value):
  (+old,(prior,edited,_)) = effect
  -native = Update.matches(T,table,Update.extent(T,table),write,read)
  +fixed = Laws.same_address(depth,write,read)
  (old,(prior,Equal.trans(Array<T> & T,Array.get(T,after,read),
    (after,Bool.pick(T,native,add(old,value),old)),(after,Bool.pick(T,fixed,add(old,value),old)),edited,
    Equal.cong(Bool,Array<T> & T,flag => (after,Bool.pick(T,flag,add(old,value),old)),native,fixed,same))))

def deposit_from_tree(~T: Data,~add: T -> T -> T,-table: Array<T>,+depth: Nat,+write: U32,+read: U32,+value: T,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},valid: Address.AtDepth(T,depth,table),saved: U.Snapshot(T,table)) ->
  Laws.MaskedEffect(~T,~add,depth,table,Sweep.add_mass(~T,~add,write,value,table),write,read,value):
  (+tree,+same) = saved
  %same : Laws.MaskedEffect(~T,~add,depth,_,Sweep.add_mass(~T,~add,write,value,_),write,read,value)
  observe(~T,~add,depth,U.build(T,tree),Sweep.add_mass(~T,~add,write,value,U.build(T,tree)),write,read,value,
    Update.codec_array_deposit_read_exact(~T,~add,U.build(T,tree),write,read,value),
    match_masked(T,tree,depth,write,read,scope,AddrProof.transport_depth(T,depth,U.build(T,tree),table,same,valid)))

def Laws.codec_histogram_deposit_at_masked_address(T,add,table,depth,write,read,value,scope,shape):
  deposit_from_tree(~T,~add,table,depth,write,read,value,scope,shape,U.snapshot(T,table))

def unmask(+depth: Nat,+at: U32,+scope: {Nat.is_le(depth,31n) == True{} : Bool},
  fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool}) ->
  {U32.to_nat(Hist.address(Address.width(depth),at)) == U32.to_nat(at) : Nat}:
  +masked = U32.to_nat(Hist.address(Address.width(depth),at))
  +route = Address.native_route(depth,at)
  Equal.trans(Nat,masked,route,U32.to_nat(at),Equal.sym(Nat,route,masked,
    masked_position(depth,at,Address.codec_array_masked_position_exact(depth,at,scope))),
    Address.codec_array_position_exact(depth,at,scope,fits))

def Laws.codec_histogram_in_range_mask_exact(depth,write,read,scope,write_fit,read_fit):
  +left = U32.to_nat(Hist.address(Address.width(depth),write))
  +right = U32.to_nat(Hist.address(Address.width(depth),read))
  +x = U32.to_nat(write)
  +y = U32.to_nat(read)
  Equal.trans(Bool,Nat.is_eq(left,right),Nat.is_eq(x,right),Nat.is_eq(x,y),
    Equal.cong(Nat,Bool,n => Nat.is_eq(n,right),left,x,unmask(depth,write,scope,write_fit)),
    Equal.cong(Nat,Bool,n => Nat.is_eq(x,n),right,y,unmask(depth,read,scope,read_fit)))
