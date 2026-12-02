import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecFreeRows.bend as Free
import ./Bits.bend as Bits
import ./CodecBinomialLaws.bend as Binomial
import ./CodecRowSweepTransferLaws.bend as Transfer

# 317. Exact weight of the tracked row groups

def Scaled(~D: Data,~scale: Nat -> D -> D,~mass: D -> Nat) -> Type:
  @+factor: Nat -> @+value: D -> {mass(scale(factor,value)) == Nat.mul(factor,mass(value)) : Nat}

def ScaledAt(~D: Data,~scale: Nat -> D -> D,~E: Data,~mass: E -> D -> Nat) -> Type:
  @+env: E -> @+weight: Nat -> @+amount: D -> {mass(env,scale(weight,amount)) == Nat.mul(weight,mass(env,amount)) : Nat}

def active(source: Sweep.State) -> Nat:
  Sweep.State{count,_,_,_} = source
  count

def opened_group(~D: Data,+opened: Nat,kept: Nat,dropped: Nat,amount: D,source: Sweep.State) -> Sweep.Change<D>:
  Sweep.Change{Nat.add(active(source),opened),Nat.add(kept,opened),dropped,amount}

def open_contribution(+left: Nat,+opened: Nat,kept: Nat,dropped: Nat,amount: Nat,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,
  row: Free.Row,+source: Sweep.State,at: U32) -> Nat:
  Transfer.choices(suffix,cap,modulus_tail,row,source,
    opened_group(~Nat,opened,kept,dropped,Nat.mul(Binomial.choices(opened,left),amount),source),at)

def open_count(left: Nat,+opened: Nat,+kept: Nat,+dropped: Nat,+amount: Nat,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,
  +row: Free.Row,+source: Sweep.State,+at: U32) -> Nat:
  match left:
    case 0n: open_contribution(0n,opened,kept,dropped,amount,suffix,cap,modulus_tail,row,source,at)
    case 1n++k:
      Nat.add(open_contribution(1n+k,opened,kept,dropped,amount,suffix,cap,modulus_tail,row,source,at),
        open_count(k,1n+opened,kept,dropped,amount,suffix,cap,modulus_tail,row,source,at))

# Guarantees: the actual start-columns loop adds the exact binomial-weighted sum over all remaining newly opened counts.
# Why it matters: one grouped write counts precisely the choices of labelled unstarted columns, without enumerating them.
law codec_row_sweep_start_columns_exact:
  for ~D: Data
  for ~add: D -> D -> D
  for ~scale: Nat -> D -> D
  for ~E: Data
  for ~mass: E -> D -> Nat
  for ~sum: Transfer.AdditiveAt(~D,~add,~E,~mass)
  for ~scaled: ScaledAt(~D,~scale,~E,~mass)
  for +env: E
  for +left: Nat
  for +opened: Nat
  for +kept: Nat
  for +dropped: Nat
  for +amount: D
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +row: Free.Row
  for +source: Sweep.State
  for +depth: Nat
  for +at: U32
  for +prior: Nat
  for table: Array<D>
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),Bits.word_range(depth)) == True{} : Bool}
  for +fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool}
  for +within: {Nat.is_le(Nat.add(active(source),Nat.add(opened,left)),suffix) == True{} : Bool}
  for known: Transfer.At(~D,~E,~mass,env,depth,at,prior,table)
  Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(prior,open_count(left,opened,kept,dropped,mass(env,amount),suffix,cap,modulus_tail,row,source,at)),
    Sweep.start_columns(~D,~add,~scale,left,opened,Binomial.choices(opened,left),kept,dropped,amount,
      Sweep.Limits{suffix,cap,1n+modulus_tail},row,source,table))

def keep(+dropped: Nat,source: Sweep.State) -> Nat:
  Nat.sub(active(source),dropped)

def drop_weight(+dropped: Nat,source: Sweep.State) -> Nat:
  Binomial.choices(dropped,keep(dropped,source))

def drop_contribution(+dropped: Nat,amount: Nat,+suffix: Nat,cap: Nat,modulus_tail: Nat,
  row: Free.Row,+source: Sweep.State,at: U32) -> Nat:
  open_count(Nat.sub(suffix,active(source)),0n,keep(dropped,source),dropped,Nat.mul(drop_weight(dropped,source),amount),
    suffix,cap,modulus_tail,row,source,at)

def drop_count(left: Nat,+dropped: Nat,+amount: Nat,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,
  +row: Free.Row,+source: Sweep.State,+at: U32) -> Nat:
  match left:
    case 0n: drop_contribution(dropped,amount,suffix,cap,modulus_tail,row,source,at)
    case 1n+k:
      Nat.add(drop_contribution(dropped,amount,suffix,cap,modulus_tail,row,source,at),
        drop_count(k,1n+dropped,amount,suffix,cap,modulus_tail,row,source,at))

# Guarantees: the actual use-columns loop adds the two binomial-weighted sums at every observed destination.
# Why it matters: the complete native group walk preserves the multiplicities of both started and unstarted labelled columns.
law codec_row_sweep_use_columns_exact:
  for ~D: Data
  for ~add: D -> D -> D
  for ~scale: Nat -> D -> D
  for ~E: Data
  for ~mass: E -> D -> Nat
  for ~sum: Transfer.AdditiveAt(~D,~add,~E,~mass)
  for ~scaled: ScaledAt(~D,~scale,~E,~mass)
  for +env: E
  for +left: Nat
  for +dropped: Nat
  for +amount: D
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +row: Free.Row
  for +source: Sweep.State
  for +depth: Nat
  for +at: U32
  for +prior: Nat
  for table: Array<D>
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),Bits.word_range(depth)) == True{} : Bool}
  for +fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool}
  for +active_ok: {Nat.is_le(active(source),suffix) == True{} : Bool}
  for +within: {Nat.is_le(Nat.add(dropped,left),active(source)) == True{} : Bool}
  for known: Transfer.At(~D,~E,~mass,env,depth,at,prior,table)
  Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(prior,drop_count(left,dropped,mass(env,amount),suffix,cap,modulus_tail,row,source,at)),
    Sweep.use_columns(~D,~add,~scale,left,dropped,drop_weight(dropped,source),amount,
      Sweep.Limits{suffix,cap,1n+modulus_tail},row,source,table))

def source_state(+cap: Nat,+modulus_tail: Nat,index: Nat) -> Sweep.State:
  Sweep.recover(cap,Nat.divmod(index,1n+modulus_tail))

def source_count(empty: Bool,+amount: Nat,index: Nat,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,row: Free.Row,at: U32) -> Nat:
  match empty:
    case True{}: 0n
    case False{}:
      +source = source_state(cap,modulus_tail,index)
      drop_count(Sweep.room(cap,source),0n,amount,suffix,cap,modulus_tail,row,source,at)

# Guarantees: the dispatcher enumerates the exact grouped contribution of a decoded source slot and skips empty coefficients.
# Why it matters: each source read in the row sweep reduces to this count while preserving destination depth.
law codec_row_sweep_distribute_exact:
  for ~D: Data
  for ~add: D -> D -> D
  for ~scale: Nat -> D -> D
  for ~E: Data
  for ~mass: E -> D -> Nat
  for ~sum: Transfer.AdditiveAt(~D,~add,~E,~mass)
  for ~scaled: ScaledAt(~D,~scale,~E,~mass)
  for +env: E
  for +empty: Bool
  for +value: D
  for +index: Nat
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +row: Free.Row
  for +depth: Nat
  for +at: U32
  for +prior: Nat
  for table: Array<D>
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),Bits.word_range(depth)) == True{} : Bool}
  for fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool}
  for index_ok: {Nat.is_le(1n+index,Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail})) == True{} : Bool}
  for known: Transfer.At(~D,~E,~mass,env,depth,at,prior,table)
  Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(prior,source_count(empty,mass(env,value),index,suffix,cap,modulus_tail,row,at)),
    Sweep.distribute(~D,~add,~scale,empty,value,index,Sweep.Limits{suffix,cap,1n+modulus_tail},row,table))

def affordable_drop(+cap: Nat,+dropped: Nat,source: Sweep.State) -> Bool:
  Sweep.State{active,_,holes,_} = source
  Bool.and(Nat.is_le(dropped,active),Nat.is_le(Nat.add(holes,dropped),cap))

# Guarantees: the hole cutoff of an actual decoded source slot includes exactly the affordable dropped counts.
# Why it matters: the grouped proof covers all legal row choices at every position visited by the source scan.
law codec_row_sweep_source_room_exact:
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +index: Nat
  for +dropped: Nat
  for in_range: {Nat.is_le(1n+index,Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail})) == True{} : Bool}
  -source = source_state(cap,modulus_tail,index)
  {Nat.is_le(dropped,Sweep.room(cap,source)) == affordable_drop(cap,dropped,source) : Bool}
