import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecResidual.bend as Residual
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofWordLaws.bend as Physical
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepRestoredLaws.bend as Restored
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepWordsLaws.bend as Words

# 369. Fixed cells of a packed prefix restoration

def FixedAt(+rows: Nat,+open: Nat,+suffix: Nat,+quota: Nat,+word: Word(Nat.mul(1n+suffix,rows)),+accepts: Bool,state: Residual.State) -> Data:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +factors = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
      +pending = Words.to_grid(rows,1n+suffix,Words.decode(rows,1n+suffix,word))
      {Replay.fixed_cells(rows,suffix,pending,Trace.factor_context(quota,factors),0n) == accepts : Bool}

# Guarantees: the fixed-cell test on any packed continuation compares exactly its candidate top slice with the consumed bits.
# Why it matters: the same test excludes incompatible words and accepts every completion of the supplied prefix.
law codec_row_sweep_fixed_packed_top:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +quota: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +candidate: Word(seen)
  for +lower: Word(1n+bottom)
  for +rest: Word(Nat.mul(suffix,Nat.add(seen,1n+bottom)))
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -state = Native.reached(Live.key(rows,suffix,done,playable,cap),Live.prefix_bits(rows,seen,done,upper))
  -matches = Cmp.is_eq(Word.cmp(seen,Physical.flip(seen,candidate),Physical.flip(seen,upper)))
  FixedAt(rows,1n+bottom,suffix,quota,Restored.word(seen,1n+bottom,suffix,candidate,lower,rest),matches,state)

# Guarantees: the packed restoration of the consumed top bits always passes the actual live replay's fixed-cell test.
# Why it matters: each unread suffix can be compared with the corresponding full catalog word directly.
law codec_row_sweep_restored_fixed:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +quota: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +lower: Word(1n+bottom)
  for +rest: Word(Nat.mul(suffix,Nat.add(seen,1n+bottom)))
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -state = Native.reached(Live.key(rows,suffix,done,playable,cap),Live.prefix_bits(rows,seen,done,upper))
  FixedAt(rows,1n+bottom,suffix,quota,Restored.word(seen,1n+bottom,suffix,upper,lower,rest),True{},state)
