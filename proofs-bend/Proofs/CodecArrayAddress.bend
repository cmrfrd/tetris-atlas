import Base
import ./CodecArrayAddressLaws.bend as Laws
import ./CodecHistogram.bend as HistProof
import ./Bits.bend as Bits
import ./Arithmetic.bend as A
import ./Equality.bend as Logic
import ./CodecRoofDenseBudget.bend as Decision

def all_from(~test: @parameter: Nat -> @+value: Nat -> Bool, +parameter: Nat, count: Nat, +start: Nat) -> Bool:
  match count:
    case 0n: True{}
    case 1n+k: Bool.and(test(parameter,start),all_from(~test,parameter,k,1n+start))

def checked_at(~test: @parameter: Nat -> @+value: Nat -> Bool,  +parameter: Nat, +index: Nat, +count: Nat, +start: Nat,
  within: {Nat.is_le(1n+index,count) == True{} : Bool}, proof: {all_from(~test,parameter,count,start) == True{} : Bool}) ->
  {test(parameter,Nat.add(index,start)) == True{} : Bool}:
  match index count:
    case _ 0n: Empty.absurd({test(parameter,Nat.add(index,start)) == True{} : Bool},A.false_true(within))
    case 0n 1n+k: Logic.and_left(test(parameter,start),all_from(~test,parameter,k,1n+start),proof)
    case 1n++i 1n+k:
      +next: Nat = 1n+start
      Equal.trans(Bool,test(parameter,1n+Nat.add(i,start)),test(parameter,Nat.add(i,next)),True{},
        Equal.cong(Nat,Bool,n => test(parameter,n),1n+Nat.add(i,start),Nat.add(i,next),
          Equal.sym(Nat,Nat.add(i,next),1n+Nat.add(i,start),A.add_succ(i,start))),
        checked_at(~test,parameter,i,k,next,within,Logic.and_right(test(parameter,start),all_from(~test,parameter,k,next),proof)))

def checked_from_zero(~test: @parameter: Nat -> @+value: Nat -> Bool, +parameter: Nat, +index: Nat, +count: Nat,
  within: {Nat.is_le(1n+index,count) == True{} : Bool}, proof: {all_from(~test,parameter,count,0n) == True{} : Bool}) ->
  {test(parameter,index) == True{} : Bool}:
  Equal.trans(Bool,test(parameter,index),test(parameter,Nat.add(index,0n)),True{},
    Equal.cong(Nat,Bool,n => test(parameter,n),index,Nat.add(index,0n),Equal.sym(Nat,Nat.add(index,0n),index,A.add_zero(index))),
    checked_at(~test,parameter,index,count,0n,within,proof))

def routes_at(depth: Nat, +idx: Nat) -> Bool:
  Nat.is_eq(Laws.route(depth,idx),idx)

def routes_at_depth(_: Nat, +depth: Nat) -> Bool:
  all_from(~routes_at,depth,Bits.word_range(depth),0n)

def Laws.codec_histogram_small_address(depth,slot,depth_ok,slot_ok):
  Decision.equal_nat(Laws.route(depth,slot),slot,
    checked_from_zero(~routes_at,depth,slot,Bits.word_range(depth),slot_ok,
      checked_from_zero(~routes_at_depth,0n,depth,9n,depth_ok,{==})))

def Laws.codec_histogram_small_allocation(slots,lower):
  checked_from_zero(~Laws.allocated,0n,slots,202n,lower,{==})

def append_cert(-T: Data,+depth: Nat,+value: T, +proof: {Laws.perfect(T,depth,Array.new(T,depth,value)) == True{} : Bool}) ->
  {Laws.perfect(T,1n+depth,Array.new(T,1n+depth,value)) == True{} : Bool}:
  +child = Laws.perfect(T,depth,Array.new(T,depth,value))
  Equal.trans(Bool,Bool.and(child,child),child,True{},
    Equal.cong(Bool,Bool,accepted => Bool.and(accepted,child),child,True{},proof),proof)

def Laws.codec_histogram_new_perfect(T,depth,value):
  match depth:
    case 0n: {==}
    case 1n++k: append_cert(T,k,value,Laws.codec_histogram_new_perfect(T,k,value))

def Laws.codec_histogram_new_width(T,depth,value):
  match depth:
    case 0n: {==}
    case 1n++k:
      Equal.cong(Array<T> & U32,Array<T> & U32,child => Array.size.node(T,Array.new(T,k,value),child),
        Array.size(T,Array.new(T,k,value)),(Array.new(T,k,value),Laws.width(k)),
        Laws.codec_histogram_new_width(T,k,value))
