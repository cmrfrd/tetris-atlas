import Base
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecPacked.bend as Pack
import ./CodecRoofEmitLaws.bend as Emit
import ./Bits.bend as Bits

# 126. Hole support and terminal histogram bounds

def HolesAtMost(+limit: Nat,bins: +List<Weights.Bin>) -> Data:
  match bins:
    case Nil{}: Unit
    case Con{Weights.Bin{holes,_,_},rest}:
      Sigma<&2,&2,{Nat.is_le(holes,limit) == True{} : Bool},_ => HolesAtMost(limit,rest)>

# Guarantees: the native histogram depth is at most eight and its capacity covers every reserved slot.
# Why it matters: terminal allocation is bounded for every requested cap.
law codec_roof_histogram_allocation:
  for +cap: Nat
  {Bool.and(Nat.is_le(Pack.slot_depth(Upper.spectrum_slots(cap)),8n),
    Nat.is_le(Upper.spectrum_slots(cap),Bits.word_range(Pack.slot_depth(Upper.spectrum_slots(cap))))) == True{} : Bool}

# Guarantees: capping and shifting a geometrically bounded spectrum admits every retained even and odd address.
# Why it matters: the proof supplies the exact deposit bounds for the production terminal allocation.
law codec_roof_shift_emit_admitted:
  for +bins: +List<Weights.Bin>
  for +limit: Nat
  for +extra: Nat
  for +flip: Bool
  for +cap: Nat
  for +geometric: {Nat.is_le(Nat.add(limit,extra),70n) == True{} : Bool}
  for prior: HolesAtMost(limit,bins)
  Emit.Admitted(Pack.slot_depth(Upper.spectrum_slots(cap)),Weights.shift(bins,extra,flip,cap))

# Guarantees: shifting a spectrum increases the geometric support bound by at most the column's hole cost.
# Why it matters: the middle-stage invariant can track hole support across the ten columns.
law codec_roof_shift_holes_bounded:
  for +bins: +List<Weights.Bin>
  for +limit: Nat
  for +extra: Nat
  for +flip: Bool
  for +cap: Nat
  for prior: HolesAtMost(limit,bins)
  HolesAtMost(Nat.add(limit,extra),Weights.shift(bins,extra,flip,cap))

# Guarantees: merging two spectra keeps their common hole support bound, for every digit radix.
# Why it matters: merging geometrically equivalent histories cannot introduce a new hole label.
law codec_roof_merge_holes_bounded:
  for +left: +List<Weights.Bin>
  for +right: +List<Weights.Bin>
  for +limit: Nat
  for +base: Nat
  for +left_ok: HolesAtMost(limit,left)
  for +right_ok: HolesAtMost(limit,right)
  HolesAtMost(limit,Weights.merge_at(left,right,base))

# Guarantees: the production coefficient join preserves a common bound on both inputs' hole labels.
# Why it matters: the actual hash layer can merge histories without enlarging the geometric support.
law codec_roof_native_merge_holes_bounded:
  for +left: +List<Weights.Bin>
  for +right: +List<Weights.Bin>
  for +limit: Nat
  for left_ok: HolesAtMost(limit,left)
  for right_ok: HolesAtMost(limit,right)
  HolesAtMost(limit,Weights.add(left,right))
