import Base
import ../Tetris/CodecPacked.bend as Packed
import ./Bits.bend as Bits

# 400. Capacity of the native packed array

def Allocates(+slots: Nat,+depth: Nat) -> Data:
  Sigma<&2,&2,{Nat.is_le(depth,16n) == True{} : Bool},_ =>
    {Nat.is_le(slots,Bits.word_range(depth)) == True{} : Bool}>

# Guarantees: for at most 2^16 requested slots, the actual array depth is at most 16 and its capacity covers the request.
# Why it matters: the tracked row sweep can safely address every logical slot in the array it allocates.
law codec_slot_depth_bounded:
  for +slots: Nat
  for fits: {Nat.is_le(slots,Bits.word_range(16n)) == True{} : Bool}
  Allocates(slots,Packed.slot_depth(slots))
