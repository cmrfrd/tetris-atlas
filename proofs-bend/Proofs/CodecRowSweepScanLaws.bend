import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecPacked.bend as Packed
import ./Bits.bend as Bits
import ./CodecRowSweepTransferLaws.bend as Transfer
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepMatrixLaws.bend as Matrix

# 322. Whole tracked sweep on a natural coefficient vector

def Reads(~D: Data,~E: Data,~mass: E -> D -> Nat,+env: E,values: +List<Nat>,+index: Nat,-native: Array<D>) -> Data:
  match values:
    case Nil{}: Unit
    case Con{head,tail}:
      Sigma<&2,&2,{Transfer.read(~D,~E,~mass,env,U32.from_nat(index),native) == head : Nat},
        _ => Reads(~D,~E,~mass,env,tail,1n+index,native)>

def dot(values: +List<Nat>,+index: Nat,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+at: U32) -> Nat:
  match values:
    case Nil{}: 0n
    case Con{head,tail}:
      Nat.add(Nat.mul(Matrix.weight(index,suffix,cap,modulus_tail,row,at),head),dot(tail,1n+index,suffix,cap,modulus_tail,row,at))

def row_values(left: Nat,+at: Nat,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+values: +List<Nat>) -> +List<Nat>:
  match left:
    case 0n: []
    case 1n+k:
      Con{dot(values,0n,suffix,cap,modulus_tail,row,U32.from_nat(at)),row_values(k,1n+at,suffix,cap,modulus_tail,row,values)}

def scan(rows: Nat,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+ones: U32,+zeros: U32,+common: U32,+occupied: U32,values: +List<Nat>) -> +List<Nat>:
  match rows:
    case 0n: values
    case 1n++k:
      slots = Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail})
      scan(k,suffix,cap,modulus_tail,ones,zeros,common,occupied,
        row_values(slots,0n,suffix,cap,modulus_tail,Free.row_masks(k,ones,zeros,common,occupied),values))

def sized(+suffix: Nat,+cap: Nat,+modulus_tail: Nat) -> Nat:
  Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail})

def depth(+suffix: Nat,+cap: Nat,+modulus_tail: Nat) -> Nat:
  Packed.slot_depth(sized(suffix,cap,modulus_tail))

def seed_values(left: Nat,+at: Nat) -> +List<Nat>:
  match left:
    case 0n: []
    case 1n+k: Con{Bool.pick(Nat,Nat.is_eq(0n,at),1n,0n),seed_values(k,1n+at)}

def initial(~D: Data,~lift: Nat -> D,+suffix: Nat,+cap: Nat,+modulus_tail: Nat) -> Array<D>:
  Array.set(D,Array.new(D,depth(suffix,cap,modulus_tail),lift(0n)),0,lift(1n))

# Guarantees: after all rows, each native slot equals the corresponding natural coefficient of the repeated row-matrix update.
# Why it matters: exactness relative to labelled boards can now be proved entirely on natural counts.
law codec_row_sweep_scan_exact:
  for ~D: Data
  for ~add: D -> D -> D
  for ~scale: Nat -> D -> D
  for ~is_zero: D -> Bool
  for ~lift: Nat -> D
  for ~E: Data
  for ~mass: E -> D -> Nat
  for ~sum: Transfer.AdditiveAt(~D,~add,~E,~mass)
  for ~scaled: Groups.ScaledAt(~D,~scale,~E,~mass)
  for ~sound: Matrix.SoundZero(~D,~is_zero,~E,~mass)
  for +env: E
  for +rows: Nat
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  for +values: +List<Nat>
  for source: Array<D>
  for +scope: {Nat.is_le(depth(suffix,cap,modulus_tail),31n) == True{} : Bool}
  for +capacity: {Nat.is_le(sized(suffix,cap,modulus_tail),Bits.word_range(depth(suffix,cap,modulus_tail))) == True{} : Bool}
  for +zero: {mass(env,lift(0n)) == 0n : Nat}
  for width: {List.length(&2,Nat,values) == sized(suffix,cap,modulus_tail) : Nat}
  for known: Reads(~D,~E,~mass,env,values,0n,source)
  Reads(~D,~E,~mass,env,scan(rows,suffix,cap,modulus_tail,ones,zeros,common,occupied,values),0n,Sweep.scan(~D,~add,~scale,~is_zero,~lift,rows,Sweep.Limits{suffix,cap,1n+modulus_tail},ones,zeros,common,occupied,source))

# Guarantees: the actual initialized tracked scan yields exactly the natural coefficient vector for every row.
# Why it matters: the final tally can use the pure recurrence from one empty history.
law codec_row_sweep_initialized_exact:
  for ~D: Data
  for ~add: D -> D -> D
  for ~scale: Nat -> D -> D
  for ~is_zero: D -> Bool
  for ~lift: Nat -> D
  for ~E: Data
  for ~mass: E -> D -> Nat
  for ~sum: Transfer.AdditiveAt(~D,~add,~E,~mass)
  for ~scaled: Groups.ScaledAt(~D,~scale,~E,~mass)
  for ~sound: Matrix.SoundZero(~D,~is_zero,~E,~mass)
  for +env: E
  for +rows: Nat
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  for +scope: {Nat.is_le(depth(suffix,cap,modulus_tail),31n) == True{} : Bool}
  for +capacity: {Nat.is_le(sized(suffix,cap,modulus_tail),Bits.word_range(depth(suffix,cap,modulus_tail))) == True{} : Bool}
  for +zero: {mass(env,lift(0n)) == 0n : Nat}
  for one: {mass(env,lift(1n)) == 1n : Nat}
  -values = seed_values(sized(suffix,cap,modulus_tail),0n)
  -source = initial(~D,~lift,suffix,cap,modulus_tail)
  Reads(~D,~E,~mass,env,scan(rows,suffix,cap,modulus_tail,ones,zeros,common,occupied,values),0n,
    Sweep.scan(~D,~add,~scale,~is_zero,~lift,rows,Sweep.Limits{suffix,cap,1n+modulus_tail},ones,zeros,common,occupied,source))
