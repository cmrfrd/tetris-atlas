import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Bits.bend as Bits
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepLiveResidueLaws.bend as Residue
import ./CodecRowSweepMatrixLaws.bend as Matrix
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecRowSweepScanLaws.bend as Scan
import ./CodecRowSweepTransferLaws.bend as Credit
import ./CodecWordPopulationLaws.bend as Ref

# 376. Reference count of the production tracked branch

def AllocationAt(+suffix: Nat,+cap: Nat,+quota: Nat) -> Data:
  +depth = Scan.depth(suffix,cap,quota)
  Sigma<&2,&2,{Nat.is_le(depth,31n) == True{} : Bool},_ =>
    {Nat.is_le(Scan.sized(suffix,cap,quota),Bits.word_range(depth)) == True{} : Bool}>

def Allocation(+quota: Nat,prefix: Factored.Prefix) -> Data:
  Factored.TailFactors{_,suffix,cap,_,_,_,_,_,_} = prefix
  AllocationAt(suffix,cap,quota)

def TrackedAt(~D: Data,~add: D -> D -> D,~scale: Nat -> D -> D,~free_scale: Nat -> D -> D,~is_zero: D -> Bool,~lift: Nat -> D,~E: Data,
  ~mass: E -> D -> Nat,+env: E,+rows: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+state: Residual.State) -> Type:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +remaining = Call.remaining(rows,bottom,suffix)
      +saved = Ref.seen(Route.grow(prefix,Ref.Root{}))
      @_:{Call.tracks(rows,bottom,current,left,factors) == True{} : Bool} ->
        {mass(env,Sweep.count_with(~D,~add,~scale,~free_scale,~is_zero,~lift,Residual.rules(key),remaining,state)) ==
          Codec.count(remaining,Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved)) : Nat}

# Guarantees: at a valid typed live prefix, the actual count call gives the catalog subtree size if dispatch tracks holes and its arithmetic contracts hold.
# Why it matters: the branch's proof covers the executable splitter, array allocation, coefficient transfer and terminal tally.
law codec_row_sweep_native_tracked_reference:
  for ~D: Data
  for ~add: D -> D -> D
  for ~scale: Nat -> D -> D
  for ~free_scale: Nat -> D -> D
  for ~is_zero: D -> Bool
  for ~lift: Nat -> D
  for ~E: Data
  for ~mass: E -> D -> Nat
  for ~sum: Credit.AdditiveAt(~D,~add,~E,~mass)
  for ~scaled: Groups.ScaledAt(~D,~scale,~E,~mass)
  for ~sound: Matrix.SoundZero(~D,~is_zero,~E,~mass)
  for +env: E
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  for zero: {mass(env,lift(0n)) == 0n : Nat}
  for one: {mass(env,lift(1n)) == 1n : Nat}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  -prefix = Live.prefix_bits(rows,seen,done,upper)
  TrackedAt(~D,~add,~scale,~free_scale,~is_zero,~lift,~E,~mass,env,rows,bottom,suffix,key,prefix,Native.reached(key,prefix))

# Guarantees: at a valid typed live prefix, the tracked scalar count returns the exact catalog subtree size.
# Why it matters: the scalar branch discharges both the arithmetic and allocation contracts at the actual prefix.
law codec_row_sweep_native_tracked_scalar:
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
  TrackedAt(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar_scale,~Sweep.scalar_zero,~Sweep.scalar,~Unit,~(_ => Sweep.scalar),Unit{},
    rows,bottom,suffix,key,prefix,Native.reached(key,prefix))

def TableBounds(+rows: Nat,+suffix: Nat,+quota: Nat,+budget: Nat) -> Data:
  Sigma<&2,&2,{Nat.is_le(rows,28n) == True{} : Bool},_ =>
    Sigma<&2,&2,{Nat.is_le(suffix,13n) == True{} : Bool},_ =>
      Sigma<&2,&2,{Nat.is_le(1n+quota,4n) == True{} : Bool},_ =>
        {Sweep.tracks_holes(rows,suffix,budget) == True{} : Bool}>>>

# Guarantees: the actual tracked dispatch supplies the row, suffix, modulus and cap premises of the logical table bound.
# Why it matters: the production arguments now meet the existing logical sixteen-bit bound's hypotheses.
law codec_row_sweep_native_tracked_dimensions:
  for +rows: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(rows)>
  for +common: U32
  for +occupied: U32
  for +current: U32
  for +left: U32
  for +residue: U32
  for +valid: {Catalog.valid(Live.key(rows,suffix,done,playable,cap)) == True{} : Bool}
  for enabled: {Call.tracks(rows,bottom,current,left,Call.factors(rows,bottom,suffix,
    Live.key(rows,suffix,done,playable,cap),common,occupied,current,left,residue)) == True{} : Bool}
  -key = Live.key(rows,suffix,done,playable,cap)
  -factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
  TableBounds(rows,suffix,Residue.quota(key),Bound.restored_cap(factors))
