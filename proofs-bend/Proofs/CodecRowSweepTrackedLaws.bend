import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Bits.bend as Bits
import ./CodecRowSweepLaws.bend as Bounds
import ./CodecRowSweepTransferLaws.bend as Transfer
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepMatrixLaws.bend as Matrix
import ./CodecRowSweepScanLaws.bend as Scan

# 323. Natural count of the complete tracked row-sweep path

def value(values: +List<Nat>,index: Nat) -> Nat:
  match values index:
    case Nil{} _: 0n
    case Con{head,_} 0n: head
    case Con{_,tail} 1n+k: value(tail,k)

def lane(left: Nat,+ordinal: Nat,+modulus: Nat,+need: Nat,+values: +List<Nat>) -> Nat:
  match left:
    case 0n: value(values,Bounds.finish_index(need,modulus,ordinal))
    case 1n+k: Nat.add(value(values,Bounds.finish_index(need,modulus,ordinal)),lane(k,1n+ordinal,modulus,need,values))

def count(rows: Nat,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+need: Nat,ones: U32,zeros: U32,common: U32,occupied: U32) -> Nat:
  +seed = Scan.seed_values(Scan.sized(suffix,cap,modulus_tail),0n)
  lane(Bounds.finish_last(suffix,cap),0n,1n+modulus_tail,need,
    Scan.scan(rows,suffix,cap,modulus_tail,ones,zeros,common,occupied,seed))

# Guarantees: the actual tracked count-rows path yields exactly the natural coefficient recurrence's final residue sum.
# Why it matters: subsequent labelled-board proofs can use the pure recurrence and lift the result to the actual sweep.
law codec_row_sweep_tracked_exact:
  for ~D: Data
  for ~add: D -> D -> D
  for ~scale: Nat -> D -> D
  for ~free_scale: Nat -> D -> D
  for ~is_zero: D -> Bool
  for ~lift: Nat -> D
  for ~E: Data
  for ~mass: E -> D -> Nat
  for ~sum: Transfer.AdditiveAt(~D,~add,~E,~mass)
  for ~scaled: Groups.ScaledAt(~D,~scale,~E,~mass)
  for ~sound: Matrix.SoundZero(~D,~is_zero,~E,~mass)
  for +env: E
  for +rows: Nat
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +need: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  for scope: {Nat.is_le(Scan.depth(suffix,cap,modulus_tail),31n) == True{} : Bool}
  for capacity: {Nat.is_le(Scan.sized(suffix,cap,modulus_tail),Bits.word_range(Scan.depth(suffix,cap,modulus_tail))) == True{} : Bool}
  for need_ok: {Nat.is_le(need,modulus_tail) == True{} : Bool}
  for +zero: {mass(env,lift(0n)) == 0n : Nat}
  for one: {mass(env,lift(1n)) == 1n : Nat}
  {mass(env,Sweep.count_rows(~D,~add,~scale,~free_scale,~is_zero,~lift,True{},rows,Sweep.Limits{suffix,cap,1n+modulus_tail},
     need,ones,zeros,common,occupied)) == count(rows,suffix,cap,modulus_tail,need,ones,zeros,common,occupied) : Nat}
