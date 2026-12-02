import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecFreeHistoryLaws.bend as History
import ./CodecResidualResidueLaws.bend as Residue
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepTransferLaws.bend as Credit

# 382. Production untracked entry and explicit history tally

def histories(+rows: Nat,+suffix: Nat,+radix: Residue.Radix,prefix: Factored.Prefix) -> History.Histories(suffix):
  Factored.TailFactors{_,_,_,need,ones,zeros,common,occupied,_} = prefix
  History.readout(suffix,rows,need,
    History.run(suffix,rows,0n,radix,Trace.Context{0n,Residue.quota(radix),ones,zeros,common,occupied},
      History.Population{True{},Free.Bins{[],[],[],[]}}))

def CountAt(~D: Data,~add: D -> D -> D,~scale: Nat -> D -> D,~free_scale: Nat -> D -> D,~is_zero: D -> Bool,~lift: Nat -> D,
  ~mass: D -> Nat,+rows: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,state: Residual.State) -> Type:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +radix = Residue.select(Residue.catalog_remainder(key))
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      @_:{Call.tracks(rows,bottom,current,left,factors) == False{} : Bool} ->
        {mass(Sweep.count_with(~D,~add,~scale,~free_scale,~is_zero,~lift,Residual.rules(key),Call.remaining(rows,bottom,suffix),
          Residual.Live{common,occupied,current,left,residue})) ==
          History.size(suffix,histories(rows,suffix,radix,factors)) : Nat}

# Guarantees: when the live dispatch omits hole tracking, the actual native call gives the explicit history count under exact arithmetic.
# Why it matters: the remaining catalog bridge can work directly with the row words counted by the production query.
law codec_row_sweep_untracked_history_count:
  for ~D: Data
  for ~add: D -> D -> D
  for ~scale: Nat -> D -> D
  for ~free_scale: Nat -> D -> D
  for ~is_zero: D -> Bool
  for ~lift: Nat -> D
  for ~mass: D -> Nat
  for ~sum: Credit.Additive(~D,~add,~mass)
  for ~scaled: Groups.Scaled(~D,~free_scale,~mass)
  for ~lift_ok: @+n: Nat -> {mass(lift(n)) == n : Nat}
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  CountAt(~D,~add,~scale,~free_scale,~is_zero,~lift,~mass,rows,bottom,suffix,key,
    Residue.reached(key,Live.prefix_bits(rows,seen,done,upper)))

# Guarantees: the scalar live counter gives the same physical history count at every untracked dispatch.
# Why it matters: this specialization has no additional arithmetic or allocation premise.
law codec_row_sweep_untracked_scalar_histories:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  CountAt(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar_scale,~Sweep.scalar_zero,~Sweep.scalar,~Sweep.scalar,
    rows,bottom,suffix,key,Residue.reached(key,Live.prefix_bits(rows,seen,done,upper)))
