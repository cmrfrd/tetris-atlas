import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ./CodecCatalogDigitBudgetLaws.bend as Budget
import ./CodecFreeNativeDigitsLaws.bend as Count
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecWideSelectLaws.bend as Wide

# 411. Canonical weight of the tracked wide count

def ReadyAt(+base: Nat,+rows: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+prefix: +List<Bool>,state: Residual.State) -> Type:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +n = Call.remaining(rows,bottom,suffix)
      @_:{Call.tracks(rows,bottom,current,left,factors) == True{} : Bool} ->
        Wide.Weight(base,11n,Count.count(rows,bottom,suffix,key,state),Codec.count(n,Budget.table(n,key,prefix)))

# Guarantees: when a valid typed live prefix tracks holes, the executable wide count is its exact catalog weight in at most eleven digits.
# Why it matters: the tracked route supplies the bounded operand needed by the public rank and select arithmetic.
law codec_row_sweep_native_tracked_weight:
  for +base: Nat
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  for +radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  -prefix = Live.prefix_bits(rows,seen,done,upper)
  ReadyAt(base,rows,bottom,suffix,key,prefix,Native.reached(key,prefix))
