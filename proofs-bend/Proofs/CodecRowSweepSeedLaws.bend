import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecPacked.bend as Packed
import ./Bits.bend as Bits
import ./CodecRowSweepTransferLaws.bend as Transfer

# 321. Initial coefficient of the native tracked sweep

def unit_mass(at: U32) -> Nat:
  Bool.pick(Nat,Nat.is_eq(0n,U32.to_nat(at)),1n,0n)

# Guarantees: the tracked table starts with one empty history at slot zero and none at any other in-range slot.
# Why it matters: the weighted recurrence starts from exactly one labelled empty layout.
law codec_row_sweep_initial_exact:
  for ~D: Data
  for ~lift: Nat -> D
  for ~E: Data
  for ~mass: E -> D -> Nat
  for +env: E
  for +bounds: Sweep.Bounds
  for +at: U32
  for scope: {Nat.is_le(Packed.slot_depth(Sweep.size(bounds)),31n) == True{} : Bool}
  for fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(Packed.slot_depth(Sweep.size(bounds)))) == True{} : Bool}
  for zero: {mass(env,lift(0n)) == 0n : Nat}
  for one: {mass(env,lift(1n)) == 1n : Nat}
  -depth = Packed.slot_depth(Sweep.size(bounds))
  Transfer.At(~D,~E,~mass,env,depth,at,unit_mass(at),Array.set(D,Array.new(D,depth,lift(0n)),0,lift(1n)))
