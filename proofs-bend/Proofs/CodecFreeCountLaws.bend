import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecFreeHistoryLaws.bend as History
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecRowSweepNativeFreeLaws.bend as NativeFree
import ./CodecRowSweepTransferLaws.bend as Credit
import ./CodecWordPopulationLaws.bend as Words

# 391. Exact reference count of the unrestricted output

def CountAt(+seen: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+prefix: +List<Bool>,state: Residual.State) -> Type:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +rows = Nat.add(seen,1n+bottom)
      +remaining = Nat.add(1n+bottom,Nat.mul(suffix,rows))
      +radix = Native.select(Native.catalog_remainder(key))
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +saved = Words.seen(Route.grow(prefix,Words.Root{}))
      @_:{Call.tracks(rows,bottom,current,left,factors) == False{} : Bool} ->
        {History.size(suffix,NativeFree.histories(rows,suffix,radix,factors)) ==
          Codec.count(remaining,Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved)) : Nat}

# Guarantees: the physical history population of a valid live untracked query equals the original catalog subtree count.
# Why it matters: the optimized structural count can be compared to the original dense-ID interval at any typed live prefix.
law codec_free_catalog_count:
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
  CountAt(seen,bottom,suffix,key,prefix,Native.reached(key,prefix))

def NativeAt(~D: Data,~add: D -> D -> D,~scale: Nat -> D -> D,~free_scale: Nat -> D -> D,~is_zero: D -> Bool,~lift: Nat -> D,
  ~mass: D -> Nat,+seen: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+prefix: +List<Bool>,state: Residual.State) -> Type:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +rows = Nat.add(seen,1n+bottom)
      +remaining = Call.remaining(rows,bottom,suffix)
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +saved = Words.seen(Route.grow(prefix,Words.Root{}))
      @_:{Call.tracks(rows,bottom,current,left,factors) == False{} : Bool} ->
        {mass(Sweep.count_with(~D,~add,~scale,~free_scale,~is_zero,~lift,Residual.rules(key),remaining,
          Residual.Live{common,occupied,current,left,residue})) ==
          Codec.count(remaining,Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved)) : Nat}

# Guarantees: under exact addition, free scaling and scalar lifting, the actual untracked native call has the original catalog subtree count.
# Why it matters: the arithmetic counter implements exact structural weights for typed live untracked prefixes.
law codec_row_sweep_native_untracked_catalog_count:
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
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  -prefix = Live.prefix_bits(rows,seen,done,upper)
  NativeAt(~D,~add,~scale,~free_scale,~is_zero,~lift,~mass,seen,bottom,suffix,key,prefix,Native.reached(key,prefix))

# Guarantees: the actual scalar untracked counter returns the catalog subtree count at every valid typed live prefix where the dispatch omits hole tracking.
# Why it matters: this is the unconditional arithmetic specialization for the native Nat counter.
law codec_row_sweep_scalar_untracked_catalog_count:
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
  NativeAt(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar_scale,~Sweep.scalar_zero,~Sweep.scalar,~Sweep.scalar,
    seen,bottom,suffix,key,prefix,Native.reached(key,prefix))
