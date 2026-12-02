import Base
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecPrefix.bend as Prefix
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofWordLaws.bend as Physical

# 361. Native masks of the restored partial column

type Masks is Data:
  Masks{ones: U32,zeros: U32}

def from_prefix(prefix: Factored.Prefix) -> Masks:
  Factored.TailFactors{_,_,_,_,ones,zeros,_,_,_} = prefix
  Masks{ones,zeros}

def low_pad(+open: Nat,+seen: Nat,upper: Word(seen)) -> Word(Nat.add(open,seen)):
  Prefix.join(open,seen,Word.zero(open),upper)

def packed(+open: Nat,+seen: Nat,upper: Word(seen)) -> U32:
  U32{Grid.fit(32n,Nat.add(open,seen),low_pad(open,seen,upper))}

def physical(+open: Nat,+seen: Nat,upper: Word(seen)) -> Masks:
  +word = Physical.flip(seen,upper)
  Masks{packed(open,seen,word),packed(open,seen,Word.not(seen,word))}

# Guarantees: the executable prefix factors pin each consumed top cell to its exact value and leave the entire unread lower part free.
# Why it matters: the replay's fixed-mask check enforces precisely the supplied partial column.
law codec_row_sweep_native_fixed_masks:
  for +open: Nat
  for +seen: Nat
  for +upper: Word(seen)
  for +modulus: Nat
  for +suffix: Nat
  for +common: U32
  for +occupied: U32
  for +left: U32
  for +residue: U32
  {from_prefix(Factored.prefix_factors(Nat.add(open,seen),modulus,suffix,open,common,occupied,
    Charge.pack_prefix(seen,0,upper),left,residue,Factors.OnDemand{})) == physical(open,seen,upper) : Masks}
