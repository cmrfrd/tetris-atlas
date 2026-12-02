import Base
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecPrefix.bend as Prefix
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofWordLaws.bend as Physical
import ./CodecRowSweepFixedColumnLaws.bend as Fixed
import ./CodecRowSweepFixedMasksLaws.bend as Masks
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepTraceLaws.bend as Trace

# 362. Exact admission of the restored partial column

def matches(+height: Nat,first: Word(height),masks: Masks.Masks) -> Bool:
  Masks.Masks{ones,zeros} = masks
  Fixed.matches(height,first,ones,zeros,0n)

# Guarantees: the executable fixed masks admit a complete first column exactly when its top slice is the supplied prefix, irrespective of its unread lower cells.
# Why it matters: every admitted completion has the prescribed prefix and every restoration of that prefix satisfies the masks.
law codec_row_sweep_native_fixed_admission:
  for +open: Nat
  for +seen: Nat
  for +prefix: Word(seen)
  for +candidate_top: Word(seen)
  for +lower: Word(open)
  for +modulus: Nat
  for +suffix: Nat
  for +common: U32
  for +occupied: U32
  for +left: U32
  for +residue: U32
  for +fits: {Nat.is_le(Nat.add(open,seen),32n) == True{} : Bool}
  -height = Nat.add(open,seen)
  -masks = Masks.from_prefix(Factored.prefix_factors(height,modulus,suffix,open,common,occupied,
    Charge.pack_prefix(seen,0,prefix),left,residue,Factors.OnDemand{}))
  {matches(height,Prefix.join(open,seen,lower,candidate_top),masks) ==
    Cmp.is_eq(Word.cmp(seen,candidate_top,Physical.flip(seen,prefix))) : Bool}

# Guarantees: the actual fixed-cell replay with a factor context accepts a pending rectangle exactly when the top slice of its first column matches the supplied prefix.
# Why it matters: this binds the fixed-mask condition of prefix admission to the physical board.
law codec_row_sweep_native_fixed_replay:
  for +open: Nat
  for +seen: Nat
  for +prefix: Word(seen)
  for +candidate_top: Word(seen)
  for +lower: Word(open)
  for +quota: Nat
  for +suffix: Nat
  for +remaining: Grid.Grid(suffix,Nat.add(open,seen))
  for +common: U32
  for +occupied: U32
  for +left: U32
  for +residue: U32
  for +fits: {Nat.is_le(Nat.add(open,seen),32n) == True{} : Bool}
  -height = Nat.add(open,seen)
  -columns = {Grid.Line{Prefix.join(open,seen,lower,candidate_top),remaining} : Grid.Grid(1n+suffix,height)}
  -factors = Factored.prefix_factors(height,1n+quota,suffix,open,common,occupied,
    Charge.pack_prefix(seen,0,prefix),left,residue,Factors.OnDemand{})
  {Replay.fixed_cells(height,suffix,Grid.transpose(1n+suffix,height,columns),Trace.factor_context(quota,factors),0n) ==
    Cmp.is_eq(Word.cmp(seen,candidate_top,Physical.flip(seen,prefix))) : Bool}
