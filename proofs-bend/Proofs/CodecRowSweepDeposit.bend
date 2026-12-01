import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayAddress.bend as AddressProof
import ./CodecArrayAddressLaws.bend as Address
import ./CodecArrayUpdate.bend as View
import ./CodecHistogramMasked.bend as MaskProof
import ./CodecHistogramMaskedLaws.bend as Mask
import ./CodecRowSweep.bend as SweepProof
import ./CodecRowSweepLaws.bend as Rows
import ./CodecRowSweepDepositLaws.bend as Laws

def logical_effect(~D: Data,~add: D -> D -> D,+depth: Nat,+write: U32,+read: U32,+slot: Nat,+value: D,
  -table: Array<D>,-after: Array<D>,equal: {Mask.same_address(depth,write,read) == Nat.is_eq(slot,U32.to_nat(read)) : Bool},
  effect: Mask.MaskedEffect(~D,~add,depth,table,after,write,read,value)) ->
  Laws.Observed(~D,~add,table,after,read,Nat.is_eq(slot,U32.to_nat(read)),value):
  %equal : Laws.Observed(~D,~add,table,after,read,_,value)
  effect

def observed_deposit(~D: Data,~add: D -> D -> D,+depth: Nat,+write: U32,+read: U32,+slot: Nat,+value: D,
  -table: Array<D>,+scope: {Nat.is_le(depth,31n) == True{} : Bool},
  equal: {Mask.same_address(depth,write,read) == Nat.is_eq(slot,U32.to_nat(read)) : Bool},
  shape: Address.AtDepth(D,depth,table),snapshot: View.Snapshot(D,table)) ->
  Address.AtDepth(D,depth,Sweep.add_mass(~D,~add,write,value,table)) &
    Laws.Observed(~D,~add,table,Sweep.add_mass(~D,~add,write,value,table),read,Nat.is_eq(slot,U32.to_nat(read)),value):
  (+tree,+same) = snapshot
  -copy = View.build(D,tree)
  +known : Address.AtDepth(D,depth,copy) = (%Equal.sym(Array<D>,copy,table,same) : Address.AtDepth(D,depth,_)
    shape)
  %same : Address.AtDepth(D,depth,Sweep.add_mass(~D,~add,write,value,_)) &
    Laws.Observed(~D,~add,_,Sweep.add_mass(~D,~add,write,value,_),read,Nat.is_eq(slot,U32.to_nat(read)),value)
  (Address.codec_array_deposit_preserves_depth(~D,~add,depth,View.build(D,tree),write,value,known),
    logical_effect(~D,~add,depth,write,read,slot,value,copy,Sweep.add_mass(~D,~add,write,value,copy),equal,
      Mask.codec_histogram_deposit_at_masked_address(~D,~add,View.build(D,tree),depth,write,read,value,scope,known)))

def Laws.codec_row_sweep_land_exact(D,add,suffix,cap,modulus_tail,next,first,fill,spent,occupied,residue,depth,read,value,table,shape,scope,capacity,read_fit,next_ok,affordable):
  +limit : Sweep.Bounds = Sweep.Limits{suffix,cap,1n+modulus_tail}
  +state = Laws.destination(modulus_tail,next,first,fill,spent,occupied,residue)
  +slot = Sweep.slot(limit,state)
  +write = Sweep.address(limit,state)
  +width = Bits.word_range(depth)
  +fits = A.le_trans(1n+slot,Sweep.size(limit),width,
    Rows.codec_row_sweep_row_destination_bounded(suffix,cap,modulus_tail,next,first,fill,spent,occupied,residue,next_ok,affordable),capacity)
  +address = Rows.codec_row_sweep_address_exact(limit,state,A.le_trans(1n+slot,width,Bits.word_range(32n),fits,
    AddressProof.range_monotone(depth,32n,A.le_trans(depth,31n,32n,scope,{==}))))
  +native = U32.to_nat(write)
  +other = U32.to_nat(read)
  +native_fit = A.le_left(1n+slot,1n+native,width,
    Equal.cong(Nat,Nat,n => 1n+n,slot,native,Equal.sym(Nat,native,slot,address)),fits)
  +equal = Equal.trans(Bool,Mask.same_address(depth,write,read),Nat.is_eq(native,other),Nat.is_eq(slot,other),
    Mask.codec_histogram_in_range_mask_exact(depth,write,read,scope,AddressProof.successor_le_lt(native,width,native_fit),read_fit),
    Equal.cong(Nat,Bool,n => Nat.is_eq(n,other),native,slot,address))
  observed_deposit(~D,~add,depth,write,read,slot,value,table,scope,equal,shape,View.snapshot(D,table))
