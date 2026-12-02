import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ./CodecFreeNativeDigitsLaws.bend as Count
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofBandDigitsLaws.bend as Band
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCallLaws.bend as Call

# 409. Digit normalization of the native tracked count

def NormalAt(+base: Nat,+rows: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,state: Residual.State) -> Type:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      @_:{Call.tracks(rows,bottom,current,left,factors) == True{} : Bool} ->
        Band.Normal(base,Count.count(rows,bottom,suffix,key,Residual.Live{common,occupied,current,left,residue}))

# Guarantees: when a valid typed live prefix takes the tracked route, the executable wide-count result has normalized digits.
# Why it matters: each intermediate coefficient and the final tally preserve the digit representation required by the public weight.
law codec_row_sweep_native_tracked_normal:
  for +base: Nat
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  for exact: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  -prefix = Live.prefix_bits(rows,seen,done,upper)
  NormalAt(base,rows,bottom,suffix,key,Native.reached(key,prefix))
