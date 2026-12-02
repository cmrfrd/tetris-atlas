import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ./CodecFreeDigitNormalLaws.bend as Normal
import ./CodecFreeDigitValueLaws.bend as Value
import ./CodecFreeNativeDigitsLaws.bend as Digits
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecWordPopulationLaws.bend as Words

# 396. Exact wide values at live unrestricted catalog prefixes

def ValueAt(+seen: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+prefix: +List<Bool>,state: Residual.State) -> Type:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +rows = Nat.add(seen,1n+bottom)
      +remaining = Call.remaining(rows,bottom,suffix)
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +saved = Words.seen(Route.grow(prefix,Words.Root{}))
      @_:{Call.tracks(rows,bottom,current,left,factors) == False{} : Bool} ->
        {Value.value(Normal.native_radix(),Digits.count(rows,bottom,suffix,key,Residual.Live{common,occupied,current,left,residue})) ==
          Codec.count(remaining,Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved)) : Nat}

# Guarantees: the executable wide-digit untracked count represents the exact catalog subtree size at every valid typed live prefix.
# Why it matters: no arithmetic premises remain for the actual wide row transfer on this branch.
law codec_row_sweep_native_untracked_catalog_value:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  -prefix = Live.prefix_bits(rows,seen,done,upper)
  ValueAt(seen,bottom,suffix,key,prefix,Native.reached(key,prefix))
