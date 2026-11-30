import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecRoofSpan.bend as SpanProof
import ./CodecRoofSpanWrite.bend as Observe
import ./CodecArrayAddress.bend as AP
import ./CodecArrayAddressLaws.bend as Addr
import ./CodecArrayUpdate.bend as U
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecHistogramIndex.bend as DepositProof
import ./CodecHistogramIndexLaws.bend as Deposit
import ./CodecRoofEmitLaws.bend as Laws

def Fitted(+depth: Nat,+address: U32,+want: Nat) -> Data:
  Sigma<&2,&2,{U32.to_nat(address) == want : Nat},_ =>
    {Nat.is_lt(U32.to_nat(address),Bits.word_range(depth)) == True{} : Bool}>

def exact_bound(+depth: Nat,+address: U32,+want: Nat,
  +exact: {U32.to_nat(address) == want : Nat},
  fits: {Nat.is_le(1n+want,Bits.word_range(depth)) == True{} : Bool}) -> Fitted(depth,address,want):
  (exact,Equal.trans(Bool,Nat.is_lt(U32.to_nat(address),Bits.word_range(depth)),Nat.is_lt(want,Bits.word_range(depth)),True{},
    Equal.cong(Nat,Bool,i => Nat.is_lt(i,Bits.word_range(depth)),U32.to_nat(address),want,exact),
    AP.successor_le_lt(want,Bits.word_range(depth),fits)))

def even_odd_addresses(+depth: Nat,+holes: Nat,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},
  +fits: {Nat.is_le(2n+Nat.mul(holes,2n),Bits.word_range(depth)) == True{} : Bool}) ->
  Fitted(depth,U32.from_nat(Nat.mul(holes,2n)),Nat.mul(holes,2n)) &
    Fitted(depth,U32.add(U32.from_nat(Nat.mul(holes,2n)),1),1n+Nat.mul(holes,2n)):
  +index = Nat.mul(holes,2n)
  +width = Bits.word_range(depth)
  +even = U32.from_nat(index)
  +odd = U32.add(even,1)
  +top = Bits.word_range(32n)
  +even_fit = A.le_trans(1n+index,2n+index,width,A.le_step(1n+index,1n+index,A.le_refl(1n+index)),fits)
  +max = AP.range_monotone(depth,32n,A.le_step(depth,31n,scope))
  (exact_bound(depth,even,index,Bits.u32_from_nat_exact(index,A.le_trans(1n+index,width,top,even_fit,max)),even_fit),
    exact_bound(depth,odd,1n+index,
      Equal.trans(Nat,U32.to_nat(odd),U32.to_nat(U32.from_nat(1n+index)),1n+index,
        Equal.cong(U32,Nat,U32.to_nat,odd,U32.from_nat(1n+index),SpanProof.advance_natural(1n,index)),
        Bits.u32_from_nat_exact(1n+index,A.le_trans(2n+index,width,top,fits,max))),fits))

def unchanged_or_added(~add: Digits.Number -> Digits.Number -> Digits.Number,
  -table: Array<Digits.Number>,+write: U32,+read: U32,+index: Nat,+value: Digits.Number,+old: Digits.Number,
  absolute: {U32.to_nat(write) == index : Nat},known: Laws.Read(table,read,old),
  effect: Deposit.NumericEffect(~Digits.Number,~add,table,Sweep.add_mass(~Digits.Number,~add,write,value,table),write,read,value)) ->
  Laws.Read(Sweep.add_mass(~Digits.Number,~add,write,value,table),read,Laws.update_at(~add,index,read,old,value)):
  (+prior,(before,after)) = effect
  -updated = Sweep.add_mass(~Digits.Number,~add,write,value,table)
  +number = U32.to_nat(write)
  Equal.trans(Array<Digits.Number> & Digits.Number,Array.get(Digits.Number,updated,read),
    (updated,Laws.update_at(~add,number,read,prior,value)),(updated,Laws.update_at(~add,index,read,old,value)),after,
    Equal.trans(Array<Digits.Number> & Digits.Number,
      (updated,Laws.update_at(~add,number,read,prior,value)),(updated,Laws.update_at(~add,number,read,old,value)),(updated,Laws.update_at(~add,index,read,old,value)),
      Equal.cong(Digits.Number,Array<Digits.Number> & Digits.Number,n => (updated,Laws.update_at(~add,number,read,n,value)),prior,old,
        Observe.read_value(Digits.Number,table,read,prior,old,before,known)),
      Equal.cong(Nat,Array<Digits.Number> & Digits.Number,n => (updated,Laws.update_at(~add,n,read,old,value)),number,index,absolute)))

def paired(~add: Digits.Number -> Digits.Number -> Digits.Number,
  +tree: U.Tree<Digits.Number>,+depth: Nat,+holes: Nat,+read: U32,+old: Digits.Number,+even: Digits.Number,+odd: Digits.Number,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},
  +read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  +shape: Addr.AtDepth(Digits.Number,depth,U.build(Digits.Number,tree)),
  known: Laws.Read(U.build(Digits.Number,tree),read,old),
  indices: Fitted(depth,U32.from_nat(Nat.mul(holes,2n)),Nat.mul(holes,2n)) &
    Fitted(depth,U32.add(U32.from_nat(Nat.mul(holes,2n)),1),1n+Nat.mul(holes,2n))) ->
  Laws.Read(Weights.deposit_pair(~add,holes,even,odd,U.build(Digits.Number,tree)),read,Laws.expected_pair(~add,holes,read,even,odd,old)):
  ((even_index,even_inside),(odd_index,odd_inside)) = indices
  +index = Nat.mul(holes,2n)
  +first = U32.from_nat(index)
  +second = U32.add(first,1)
  -updated = Sweep.add_mass(~Digits.Number,~add,first,even,U.build(Digits.Number,tree))
  +middle = Laws.update_at(~add,index,read,old,even)
  seen = unchanged_or_added(~add,U.build(Digits.Number,tree),first,read,index,even,old,even_index,known,
    Deposit.codec_histogram_deposit_at_index(~Digits.Number,~add,U.build(Digits.Number,tree),depth,first,read,even,scope,even_inside,read_fit,shape))
  unchanged_or_added(~add,updated,second,read,1n+index,odd,middle,odd_index,seen,
    Deposit.codec_histogram_deposit_at_index(~Digits.Number,~add,Sweep.add_mass(~Digits.Number,~add,first,even,U.build(Digits.Number,tree)),
      depth,second,read,odd,scope,odd_inside,read_fit,
      Addr.codec_array_deposit_preserves_depth(~Digits.Number,~add,depth,U.build(Digits.Number,tree),first,even,shape)))

def shape_pair(~add: Digits.Number -> Digits.Number -> Digits.Number,
  +depth: Nat,+tree: U.Tree<Digits.Number>,+holes: Nat,+even: Digits.Number,+odd: Digits.Number,
  shape: Addr.AtDepth(Digits.Number,depth,U.build(Digits.Number,tree))) ->
  Addr.AtDepth(Digits.Number,depth,Weights.deposit_pair(~add,holes,even,odd,U.build(Digits.Number,tree))):
  +first = U32.from_nat(Nat.mul(holes,2n))
  Addr.codec_array_deposit_preserves_depth(~Digits.Number,~add,depth,
    Sweep.add_mass(~Digits.Number,~add,first,even,U.build(Digits.Number,tree)),U32.add(first,1),odd,
    Addr.codec_array_deposit_preserves_depth(~Digits.Number,~add,depth,U.build(Digits.Number,tree),first,even,shape))

def move_read(-table: Array<Digits.Number>,+tree: U.Tree<Digits.Number>,+read: U32,+old: Digits.Number,
  exact: {U.build(Digits.Number,tree) == table : Array<Digits.Number>},seen: Laws.Read(table,read,old)) ->
  Laws.Read(U.build(Digits.Number,tree),read,old):
  %Equal.sym(Array<Digits.Number>,U.build(Digits.Number,tree),table,exact) : Laws.Read(_,read,old)
  seen

def through_pair(~add: Digits.Number -> Digits.Number -> Digits.Number,
  -table: Array<Digits.Number>,+depth: Nat,+more: +List<Weights.Bin>,+holes: Nat,+even: Digits.Number,+odd: Digits.Number,+read: U32,+old: Digits.Number,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},
  read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  fits: {Nat.is_le(2n+Nat.mul(holes,2n),Bits.word_range(depth)) == True{} : Bool},
  shape: Addr.AtDepth(Digits.Number,depth,table), known: Laws.Read(table,read,old),
  snap: U.Snapshot(Digits.Number,table),
  resume: @next: Array<Digits.Number> -> Addr.AtDepth(Digits.Number,depth,next) ->
    Laws.Read(next,read,Laws.expected_pair(~add,holes,read,even,odd,old)) ->
    Laws.Read(Weights.emit_with(~add,more,next),read,Laws.value_after(~add,read,more,Laws.expected_pair(~add,holes,read,even,odd,old)))) ->
  Laws.Read(Weights.emit_with(~add,more,Weights.deposit_pair(~add,holes,even,odd,table)),read,Laws.value_after(~add,read,more,Laws.expected_pair(~add,holes,read,even,odd,old))):
  (+tree,+same) = snap
  %same : Laws.Read(Weights.emit_with(~add,more,Weights.deposit_pair(~add,holes,even,odd,_)),read,Laws.value_after(~add,read,more,Laws.expected_pair(~add,holes,read,even,odd,old)))
  +previous = AP.transport_depth(Digits.Number,depth,U.build(Digits.Number,tree),table,same,shape)
  resume(Weights.deposit_pair(~add,holes,even,odd,U.build(Digits.Number,tree)),
    shape_pair(~add,depth,tree,holes,even,odd,previous),
    paired(~add,tree,depth,holes,read,old,even,odd,scope,read_fit,previous,
      move_read(table,tree,read,old,same,known),even_odd_addresses(depth,holes,scope,fits)))

def Laws.codec_roof_emit_read_exact(add,bins,table,depth,read,old,scope,read_fit,admitted,shape,known):
  match bins:
    case Nil{}: known
    case Con{Weights.Bin{+holes,+even,+odd},+more}:
      (first,remaining) = admitted
      +combined = Laws.expected_pair(~add,holes,read,even,odd,old)
      through_pair(~add,table,depth,more,holes,even,odd,read,old,scope,read_fit,first,shape,known,U.snapshot(Digits.Number,table),
        next => valid => observed => Laws.codec_roof_emit_read_exact(~add,more,next,depth,read,combined,scope,read_fit,remaining,valid,observed))
