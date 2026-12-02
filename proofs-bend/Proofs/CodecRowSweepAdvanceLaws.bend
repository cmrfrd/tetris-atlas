import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecPacked.bend as Packed
import ./Bits.bend as Bits
import ./CodecArrayUpdate.bend as View
import ./CodecRowSweepTransferLaws.bend as Transfer
import ./CodecRowSweepGroupsLaws.bend as Groups

# 318. Full source-layer transfer

def coefficient(~D: Data,+source: View.Tree<D>,index: Nat) -> D:
  Pair.snd(Array<D>,D,Array.get(D,View.build(D,source),U32.from_nat(index)))

def source_term(~D: Data,~is_zero: D -> Bool,~E: Data,~mass: E -> D -> Nat,+env: E,+index: Nat,
  suffix: Nat,cap: Nat,modulus_tail: Nat,row: Free.Row,+source: View.Tree<D>,at: U32) -> Nat:
  +value = coefficient(~D,source,index)
  Groups.source_count(is_zero(value),mass(env,value),index,suffix,cap,modulus_tail,row,at)

def scan_count(~D: Data,~is_zero: D -> Bool,~E: Data,~mass: E -> D -> Nat,+env: E,left: Nat,+index: Nat,
  +suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+source: View.Tree<D>,+at: U32) -> Nat:
  match left:
    case 0n: 0n
    case 1n+k:
      Nat.add(source_term(~D,~is_zero,~E,~mass,env,index,suffix,cap,modulus_tail,row,source,at),
        scan_count(~D,~is_zero,~E,~mass,env,k,1n+index,suffix,cap,modulus_tail,row,source,at))

# Guarantees: scanning a segment of source slots adds its exact grouped sum at every observed destination.
# Why it matters: taking the full logical segment gives the pointwise update for one complete tracked row layer.
law codec_row_sweep_advance_exact:
  for ~D: Data
  for ~add: D -> D -> D
  for ~scale: Nat -> D -> D
  for ~is_zero: D -> Bool
  for ~E: Data
  for ~mass: E -> D -> Nat
  for ~sum: Transfer.AdditiveAt(~D,~add,~E,~mass)
  for ~scaled: Groups.ScaledAt(~D,~scale,~E,~mass)
  for +env: E
  for +left: Nat
  for +index: Nat
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +row: Free.Row
  for +source: View.Tree<D>
  for +depth: Nat
  for +at: U32
  for +prior: Nat
  for target: Array<D>
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),Bits.word_range(depth)) == True{} : Bool}
  for +fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool}
  for +within: {Nat.is_le(Nat.add(index,left),Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail})) == True{} : Bool}
  for known: Transfer.At(~D,~E,~mass,env,depth,at,prior,target)
  Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(prior,scan_count(~D,~is_zero,~E,~mass,env,left,index,suffix,cap,modulus_tail,row,source,at)),
    Sweep.advance(~D,~add,~scale,~is_zero,left,index,Sweep.Limits{suffix,cap,1n+modulus_tail},row,(View.build(D,source),target)))

# Guarantees: one full production row advance into its fresh zero layer produces exactly the grouped count at each observation.
# Why it matters: the rolling scan can use the same per-row recurrence from every bounded source layer.
law codec_row_sweep_fresh_layer_exact:
  for ~D: Data
  for ~add: D -> D -> D
  for ~scale: Nat -> D -> D
  for ~is_zero: D -> Bool
  for ~lift: Nat -> D
  for ~E: Data
  for ~mass: E -> D -> Nat
  for ~sum: Transfer.AdditiveAt(~D,~add,~E,~mass)
  for ~scaled: Groups.ScaledAt(~D,~scale,~E,~mass)
  for +env: E
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +row: Free.Row
  for +source: View.Tree<D>
  for +at: U32
  for scope: {Nat.is_le(Packed.slot_depth(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail})),31n) == True{} : Bool}
  for capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),
    Bits.word_range(Packed.slot_depth(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail})))) == True{} : Bool}
  for fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(Packed.slot_depth(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail})))) == True{} : Bool}
  for zero: {mass(env,lift(0n)) == 0n : Nat}
  -slots = Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail})
  -depth = Packed.slot_depth(slots)
  Transfer.At(~D,~E,~mass,env,depth,at,scan_count(~D,~is_zero,~E,~mass,env,slots,0n,suffix,cap,modulus_tail,row,source,at),
    Sweep.advance(~D,~add,~scale,~is_zero,slots,0n,Sweep.Limits{suffix,cap,1n+modulus_tail},row,
      (View.build(D,source),Array.new(D,depth,lift(0n)))))
