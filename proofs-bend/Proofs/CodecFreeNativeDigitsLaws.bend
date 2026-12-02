import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecFreeDigitNormalLaws.bend as Normal
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCallLaws.bend as Call

# 394. Digit evidence at a live unrestricted count call

def count(+rows: Nat,+bottom: Nat,+suffix: Nat,key: Catalog.Key,state: Residual.State) -> Digits.Number:
  Sweep.count_with(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.scale_weight,~Digits.is_zero,~Digits.from_nat,
    Residual.rules(key),Call.remaining(rows,bottom,suffix),state)

def NormalAt(+rows: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,state: Residual.State) -> Type:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      @_:{Call.tracks(rows,bottom,current,left,factors) == False{} : Bool} ->
        Normal.Ready(Normal.native_radix(),count(rows,bottom,suffix,key,Residual.Live{common,occupied,current,left,residue}))

# Guarantees: the actual wide-digit row-sweep call returns normalized digits when its live dispatch skips hole tracking.
# Why it matters: the unrestricted scan's invariant applies at each valid typed prefix queried by the codec.
law codec_row_sweep_native_untracked_normal:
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
  NormalAt(rows,bottom,suffix,key,Native.reached(key,prefix))
