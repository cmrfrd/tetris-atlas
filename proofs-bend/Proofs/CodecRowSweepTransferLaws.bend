import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecFreeRows.bend as Free
import ./Bits.bend as Bits
import ./CodecArrayAddressLaws.bend as ArrayModel
import ./CodecRowSweepDepositLaws.bend as Write

# 316. Weighted single-row transfer

def read(~D: Data,~E: Data,~mass: E -> D -> Nat,+env: E,at: U32,table: Array<D>) -> Nat:
  mass(env,Pair.snd(Array<D>,D,Array.get(D,table,at)))

def At(~D: Data,~E: Data,~mass: E -> D -> Nat,+env: E,+depth: Nat,+at: U32,+count: Nat,-table: Array<D>) -> Data:
  Sigma<&2,&2,ArrayModel.AtDepth(D,depth,table),_ => {read(~D,~E,~mass,env,at,table) == count : Nat}>

def Additive(~D: Data,~add: D -> D -> D,~mass: D -> Nat) -> Type:
  @+a: D -> @+b: D -> {mass(add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}

def AdditiveAt(~D: Data,~add: D -> D -> D,~E: Data,~mass: E -> D -> Nat) -> Type:
  @+env: E -> @+a: D -> @+b: D -> {mass(env,add(a,b)) == Nat.add(mass(env,a),mass(env,b)) : Nat}

def numeric(~D: Data,~E: Data,~mass: E -> D -> Nat,+env: E,change: Sweep.Change<D>) -> Sweep.Change<Nat>:
  Sweep.Change{next,cells,debit,value} = change
  Sweep.Change{next,cells,debit,mass(env,value)}

def credit(passes: Bool,+bounds: Sweep.Bounds,state: Sweep.State,at: U32,value: Nat) -> Nat:
  match passes:
    case False{}: 0n
    case True{}: Bool.pick(Nat,Nat.is_eq(Sweep.slot(bounds,state),U32.to_nat(at)),value,0n)

def contribution(allowed: Bool,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,
  row: Free.Row,source: Sweep.State,change: Sweep.Change<Nat>,+fill: Bool,at: U32) -> Nat:
  match allowed:
    case False{}: 0n
    case True{}:
      Free.Row{_,_,full,seen,above} = row
      Sweep.State{active,+first,holes,residue} = source
      Sweep.Change{next,cells,debit,value} = change
      +occupied = Nat.add(cells,Free.flag(fill))
      +spent = Nat.add(Nat.add(holes,debit),Free.flag(Bool.and(first,Bool.not(fill))))
      +seen_above = Bool.or(above,Bool.or(first,Nat.is_lt(0n,active)))
      +passes = Bool.and(Nat.is_le(spent,cap),Free.allows_row(1n+suffix,occupied,full,seen,seen_above))
      credit(passes,Sweep.Limits{suffix,cap,1n+modulus_tail},
        Write.destination(modulus_tail,next,first,fill,spent,occupied,residue),at,value)

def NextFits(~D: Data,+suffix: Nat,change: Sweep.Change<D>) -> Data:
  Sweep.Change{next,_,_,_} = change
  {Nat.is_le(next,suffix) == True{} : Bool}

# Guarantees: the actual single-row transfer adds its sized contribution only to the matching logical bucket and preserves depth, including every rejected case.
# Why it matters: the two distinguished-cell choices and the group loops can sum independently specified contributions.
law codec_row_sweep_transfer_exact:
  for ~D: Data
  for ~add: D -> D -> D
  for ~E: Data
  for ~mass: E -> D -> Nat
  for ~sum: AdditiveAt(~D,~add,~E,~mass)
  for +env: E
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +allowed: Bool
  for +row: Free.Row
  for +source: Sweep.State
  for +change: Sweep.Change<D>
  for +fill: Bool
  for +depth: Nat
  for +at: U32
  for +prior: Nat
  for table: Array<D>
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),Bits.word_range(depth)) == True{} : Bool}
  for fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool}
  for next_ok: NextFits(~D,suffix,change)
  for known: At(~D,~E,~mass,env,depth,at,prior,table)
  At(~D,~E,~mass,env,depth,at,Nat.add(prior,contribution(allowed,suffix,cap,modulus_tail,row,source,numeric(~D,~E,~mass,env,change),fill,at)),
    Sweep.transfer(~D,~add,allowed,Sweep.Limits{suffix,cap,1n+modulus_tail},row,source,change,fill,table))

def choices(+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+source: Sweep.State,+change: Sweep.Change<Nat>,+at: U32) -> Nat:
  Free.Row{zero,one,_,_,_} = row
  Nat.add(contribution(zero,suffix,cap,modulus_tail,row,source,change,False{},at),
    contribution(one,suffix,cap,modulus_tail,row,source,change,True{},at))

# Guarantees: the production pair of first-column choices adds the sum of both guarded contributions to each observed bin.
# Why it matters: grouped transitions can count the distinguished column independently of the labelled suffix choices.
law codec_row_sweep_transfer_first_exact:
  for ~D: Data
  for ~add: D -> D -> D
  for ~E: Data
  for ~mass: E -> D -> Nat
  for ~sum: AdditiveAt(~D,~add,~E,~mass)
  for +env: E
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +row: Free.Row
  for +source: Sweep.State
  for +change: Sweep.Change<D>
  for +depth: Nat
  for +at: U32
  for +prior: Nat
  for table: Array<D>
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),Bits.word_range(depth)) == True{} : Bool}
  for fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool}
  for next_ok: NextFits(~D,suffix,change)
  for known: At(~D,~E,~mass,env,depth,at,prior,table)
  At(~D,~E,~mass,env,depth,at,Nat.add(prior,choices(suffix,cap,modulus_tail,row,source,numeric(~D,~E,~mass,env,change),at)),
    Sweep.transfer_first(~D,~add,Sweep.Limits{suffix,cap,1n+modulus_tail},row,source,change,table))
