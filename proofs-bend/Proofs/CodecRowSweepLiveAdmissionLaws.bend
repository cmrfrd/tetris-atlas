import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecResidual.bend as Residual
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepPrefixAcceptanceLaws.bend as Admission
import ./CodecRowSweepPrefixGeometryLaws.bend as Prefix
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepWholeBudgetLaws.bend as Budget
import ./CodecRowSweepWordsLaws.bend as Words

# 366. Structural replay at the actual live row-sweep cursor

# Guarantees: replay of a packed continuation uses its exact catalog hole count in the prefix admission test.
# Why it matters: the replay gate and the whole-board hole proof apply to the same arbitrary packed word.
law codec_row_sweep_prefix_word_admission:
  for +height: Nat
  for +n: Nat
  for +done: +List<Word(height)>
  for +word: Word(Nat.mul(1n+n,height))
  for +cap: Nat
  for +quota: Nat
  for +ones: U32
  for +zeros: U32
  for +fits: {Nat.is_le(height,32n) == True{} : Bool}
  -decoded = Words.decode(height,1n+n,word)
  -pending = Words.to_grid(height,1n+n,decoded)
  -geometry = Admission.joined_geometry(height,n,done,pending)
  -ctx = Prefix.prefix_context(height,done,cap,quota,ones,zeros)
  -holes = Bound.board_holes(1n+n,height,Codec.collect(Nat.mul(1n+n,height),[],word))
  {Admission.replay_succeeds(n,ctx,decoded) ==
    Bool.and(geometry,Bool.and(Replay.fixed_cells(height,n,pending,ctx,0n),Nat.is_le(holes,cap))) : Bool}

def AdmissionAt(+rows: Nat,+open: Nat,+suffix: Nat,+quota: Nat,+cap: Nat,+done: +List<Word(rows)>,
  +word: Word(Nat.mul(1n+suffix,rows)),state: Residual.State) -> Data:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +prefix = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
      +ctx = Trace.factor_context(quota,prefix)
      +decoded = Words.decode(rows,1n+suffix,word)
      +pending = Words.to_grid(rows,1n+suffix,decoded)
      +geometry = Admission.joined_geometry(rows,suffix,done,pending)
      +fixed = Replay.fixed_cells(rows,suffix,pending,ctx,0n)
      +whole = Live.prepend_columns(rows,suffix,done,word)
      +holes = Budget.word_holes(rows,Live.columns(rows,suffix,done),whole)
      {Admission.replay_succeeds(suffix,ctx,decoded) ==
        Bool.and(geometry,Bool.and(fixed,Nat.is_le(holes,cap))) : Bool}

# Guarantees: the actual live factor replay applies the whole-board row geometry and original hole cap along with its fixed-cell predicate.
# Why it matters: the native cap restoration and the completed-column occupancy are supplied by the same live cursor as the replay context.
law codec_row_sweep_live_replay_admission:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +quota: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +word: Word(Nat.mul(1n+suffix,Nat.add(seen,1n+bottom)))
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -state = Native.reached(Live.key(rows,suffix,done,playable,cap),Live.prefix_bits(rows,seen,done,upper))
  AdmissionAt(rows,1n+bottom,suffix,quota,cap,done,word,state)
