import Base
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Bits.bend as Bits
import ./CodecSlotPopulationLaws.bend as Slots
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepScanLaws.bend as Scan
import ./CodecRowSweepLaws.bend as Bounds
import ./CodecRowSweepTrackedLaws.bend as Tracked
import ./CodecRowSweepTransferLaws.bend as Credit
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepMatrixLaws.bend as Matrix

# 337. Full physical row sweep projected into the natural matrix

def indices(+n: Nat,+cap: Nat,+modulus_tail: Nat,items: +List<History.Partial<n>>) -> +List<Nat>:
  match items:
    case Nil{}: []
    case Con{head,tail}: Con{History.index(n,cap,modulus_tail,head),indices(n,cap,modulus_tail,tail)}

def vector(+n: Nat,+cap: Nat,+modulus_tail: Nat,items: +List<History.Partial<n>>) -> +List<Nat>:
  Slots.coefficients(Scan.sized(n,cap,modulus_tail),0n,indices(n,cap,modulus_tail,items))

# Guarantees: a full matrix row update yields the exact dense histogram of the independently enumerated successors.
# Why it matters: all physical occurrences sharing a slot can be combined into one coefficient of the recurring matrix.
law codec_row_sweep_layer_projection:
  for +n: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +row: Free.Row
  for +items: +List<History.Partial<n>>
  for +scope: {Nat.is_le(Scan.depth(n,cap,modulus_tail),31n) == True{} : Bool}
  for +capacity: {Nat.is_le(Scan.sized(n,cap,modulus_tail),Bits.word_range(Scan.depth(n,cap,modulus_tail))) == True{} : Bool}
  for +fit: History.AllFit(n,cap,modulus_tail,items)
  {Scan.row_values(Scan.sized(n,cap,modulus_tail),0n,n,cap,modulus_tail,row,vector(n,cap,modulus_tail,items)) ==
    vector(n,cap,modulus_tail,History.advance(n,cap,modulus_tail,row,items)) : +List<Nat>}

# Guarantees: the seeded natural recurrence agrees with concrete row expansion at every slot after every number of rows.
# Why it matters: the tracked path now counts the physical row populations all the way from the empty prefix.
law codec_row_sweep_initialized_projection:
  for +rows: Nat
  for +n: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  for +scope: {Nat.is_le(Scan.depth(n,cap,modulus_tail),31n) == True{} : Bool}
  for +capacity: {Nat.is_le(Scan.sized(n,cap,modulus_tail),Bits.word_range(Scan.depth(n,cap,modulus_tail))) == True{} : Bool}
  -seed = Scan.seed_values(Scan.sized(n,cap,modulus_tail),0n)
  -concrete = History.run(rows,n,cap,modulus_tail,ones,zeros,common,occupied,History.seed(n))
  {Scan.scan(rows,n,cap,modulus_tail,ones,zeros,common,occupied,seed) == vector(n,cap,modulus_tail,concrete) : +List<Nat>}

def physical_tally(+rows: Nat,+n: Nat,+cap: Nat,+modulus_tail: Nat,+need: Nat,
  ones: U32,zeros: U32,common: U32,occupied: U32) -> Nat:
  +items = History.run(rows,n,cap,modulus_tail,ones,zeros,common,occupied,History.seed(n))
  Tracked.lane(Bounds.finish_last(n,cap),0n,1n+modulus_tail,need,vector(n,cap,modulus_tail,items))

# Guarantees: the tracked natural count is the residue tally computed from the full concrete population.
# Why it matters: the existing native count theorem can use this tally in place of the grouped recurrence.
law codec_row_sweep_physical_tally:
  for +rows: Nat
  for +n: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +need: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  for +scope: {Nat.is_le(Scan.depth(n,cap,modulus_tail),31n) == True{} : Bool}
  for +capacity: {Nat.is_le(Scan.sized(n,cap,modulus_tail),Bits.word_range(Scan.depth(n,cap,modulus_tail))) == True{} : Bool}
  {Tracked.count(rows,n,cap,modulus_tail,need,ones,zeros,common,occupied) ==
    physical_tally(rows,n,cap,modulus_tail,need,ones,zeros,common,occupied) : Nat}

# Guarantees: the actual tracked counter returns the concrete sweep's residue tally under the native arithmetic and allocation contracts.
# Why it matters: only the interpretation of the concrete completions remains between this computation and the catalog language.
law codec_row_sweep_native_physical_tally:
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
  for +rows: Nat
  for +n: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +need: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  for +scope: {Nat.is_le(Scan.depth(n,cap,modulus_tail),31n) == True{} : Bool}
  for +capacity: {Nat.is_le(Scan.sized(n,cap,modulus_tail),Bits.word_range(Scan.depth(n,cap,modulus_tail))) == True{} : Bool}
  for need_ok: {Nat.is_le(need,modulus_tail) == True{} : Bool}
  for zero: {mass(env,lift(0n)) == 0n : Nat}
  for one: {mass(env,lift(1n)) == 1n : Nat}
  {mass(env,Sweep.count_rows(~D,~add,~scale,~free_scale,~is_zero,~lift,True{},rows,
    Sweep.Limits{n,cap,1n+modulus_tail},need,ones,zeros,common,occupied)) ==
    physical_tally(rows,n,cap,modulus_tail,need,ones,zeros,common,occupied) : Nat}
