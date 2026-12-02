import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecFreeRows.bend as Free
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayAddressLaws.bend as Address
import ./CodecArrayUpdate.bend as View
import ./Equality.bend as E
import ./CodecRowSweepDeposit.bend as WriteProof
import ./CodecRowSweepDepositLaws.bend as Write
import ./CodecRowSweepTransferLaws.bend as Laws

def unchanged(~D: Data,~E: Data,~mass: E -> D -> Nat,+env: E,+depth: Nat,+at: U32,+prior: Nat,-table: Array<D>,
  known: Laws.At(~D,~E,~mass,env,depth,at,prior,table)) -> Laws.At(~D,~E,~mass,env,depth,at,Nat.add(prior,0n),table):
  %Equal.sym(Nat,Nat.add(prior,0n),prior,A.add_zero(prior)) : Laws.At(~D,~E,~mass,env,depth,at,_,table)
  known

def read_value(~D: Data,~E: Data,~mass: E -> D -> Nat,+env: E,+at: U32,-table: Array<D>,+value: D,
  exact: {Array.get(D,table,at) == (table,value) : Array<D> & D}) ->
  {Laws.read(~D,~E,~mass,env,at,table) == mass(env,value) : Nat}:
  Equal.cong(Array<D> & D,Nat,entry => mass(env,Pair.snd(Array<D>,D,entry)),Array.get(D,table,at),(table,value),exact)

def add_if_hit(~D: Data,~add: D -> D -> D,~E: Data,~mass: E -> D -> Nat,~sum: Laws.AdditiveAt(~D,~add,~E,~mass),+env: E,hit: Bool,+old: D,+value: D) ->
  {mass(env,Bool.pick(D,hit,add(old,value),old)) == Nat.add(mass(env,old),Bool.pick(Nat,hit,mass(env,value),0n)) : Nat}:
  match hit:
    case False{}: Equal.sym(Nat,Nat.add(mass(env,old),0n),mass(env,old),A.add_zero(mass(env,old)))
    case True{}: sum(env,old,value)

def from_observation(~D: Data,~add: D -> D -> D,~E: Data,~mass: E -> D -> Nat,~sum: Laws.AdditiveAt(~D,~add,~E,~mass),+env: E,+at: U32,+hit: Bool,+value: D,
  +prior: Nat,-before: Array<D>,-after: Array<D>,known: {Laws.read(~D,~E,~mass,env,at,before) == prior : Nat},
  receipt: Write.Observed(~D,~add,before,after,at,hit,value)) ->
  {Laws.read(~D,~E,~mass,env,at,after) == Nat.add(prior,Bool.pick(Nat,hit,mass(env,value),0n)) : Nat}:
  (+old,(previous,updated)) = receipt
  -start = Laws.read(~D,~E,~mass,env,at,before)
  +new = Bool.pick(D,hit,add(old,value),old)
  +delta = Bool.pick(Nat,hit,mass(env,value),0n)
  +observed = Equal.trans(Nat,mass(env,old),start,prior,Equal.sym(Nat,start,mass(env,old),read_value(~D,~E,~mass,env,at,before,old,previous)),known)
  Equal.trans(Nat,Laws.read(~D,~E,~mass,env,at,after),mass(env,new),Nat.add(prior,delta),read_value(~D,~E,~mass,env,at,after,new,updated),
    Equal.trans(Nat,mass(env,new),Nat.add(mass(env,old),delta),Nat.add(prior,delta),add_if_hit(~D,~add,~E,~mass,~sum,env,hit,old,value),
      Equal.cong(Nat,Nat,n => Nat.add(n,delta),mass(env,old),prior,observed)))

def update_read(~D: Data,~add: D -> D -> D,~E: Data,~mass: E -> D -> Nat,~sum: Laws.AdditiveAt(~D,~add,~E,~mass),+env: E,
  +depth: Nat,+at: U32,+hit: Bool,+value: D,+prior: Nat,-before: Array<D>,-after: Array<D>,
  observed: {Laws.read(~D,~E,~mass,env,at,before) == prior : Nat},
  update: Address.AtDepth(D,depth,after) & Write.Observed(~D,~add,before,after,at,hit,value)) ->
  Laws.At(~D,~E,~mass,env,depth,at,Nat.add(prior,Bool.pick(Nat,hit,mass(env,value),0n)),after):
  (shape,receipt) = update
  (shape,from_observation(~D,~add,~E,~mass,~sum,env,at,hit,value,prior,before,after,observed,receipt))

def proved_land(~D: Data,~add: D -> D -> D,~E: Data,~mass: E -> D -> Nat,~sum: Laws.AdditiveAt(~D,~add,~E,~mass),+env: E,
  +suffix: Nat,+cap: Nat,+modulus_tail: Nat,+next: Nat,+first: Bool,+fill: Bool,+spent: Nat,+occupied: Nat,+residue: Nat,
  +depth: Nat,+at: U32,+value: D,+prior: Nat,table: Array<D>,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},
  capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),Bits.word_range(depth)) == True{} : Bool},
  fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool},
  next_ok: {Nat.is_le(next,suffix) == True{} : Bool},affordable: {Nat.is_le(spent,cap) == True{} : Bool},
  known: Laws.At(~D,~E,~mass,env,depth,at,prior,table)) ->
  Laws.At(~D,~E,~mass,env,depth,at,Nat.add(prior,Laws.credit(True{},Sweep.Limits{suffix,cap,1n+modulus_tail},
    Write.destination(modulus_tail,next,first,fill,spent,occupied,residue),at,mass(env,value))),
    Sweep.land(~D,~add,True{},Sweep.Limits{suffix,cap,1n+modulus_tail},next,Bool.or(first,fill),spent,occupied,residue,value,table)):
  (shape,observed) = known
  +limit : Sweep.Bounds = Sweep.Limits{suffix,cap,1n+modulus_tail}
  +state = Write.destination(modulus_tail,next,first,fill,spent,occupied,residue)
  -after = Sweep.land(~D,~add,True{},limit,next,Bool.or(first,fill),spent,occupied,residue,value,table)
  update_read(~D,~add,~E,~mass,~sum,env,depth,at,Nat.is_eq(Sweep.slot(limit,state),U32.to_nat(at)),value,prior,table,after,observed,
    Write.codec_row_sweep_land_exact(~D,~add,suffix,cap,modulus_tail,next,first,fill,spent,occupied,residue,
      depth,at,value,table,shape,scope,capacity,fits,next_ok,affordable))

def land_if(~D: Data,~add: D -> D -> D,~E: Data,~mass: E -> D -> Nat,~sum: Laws.AdditiveAt(~D,~add,~E,~mass),+env: E,
  +passes: Bool,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+next: Nat,+first: Bool,+fill: Bool,+spent: Nat,
  +occupied: Nat,+residue: Nat,+depth: Nat,+at: U32,+value: D,+prior: Nat,table: Array<D>,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},
  capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),Bits.word_range(depth)) == True{} : Bool},
  fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool},
  next_ok: {Nat.is_le(next,suffix) == True{} : Bool},
  pay: @_: {passes == True{} : Bool} -> {Nat.is_le(spent,cap) == True{} : Bool},
  known: Laws.At(~D,~E,~mass,env,depth,at,prior,table)) ->
  Laws.At(~D,~E,~mass,env,depth,at,Nat.add(prior,Laws.credit(passes,Sweep.Limits{suffix,cap,1n+modulus_tail},
    Write.destination(modulus_tail,next,first,fill,spent,occupied,residue),at,mass(env,value))),
    Sweep.land(~D,~add,passes,Sweep.Limits{suffix,cap,1n+modulus_tail},next,Bool.or(first,fill),spent,occupied,residue,value,table)):
  match passes:
    case False{}: unchanged(~D,~E,~mass,env,depth,at,prior,table,known)
    case True{}: proved_land(~D,~add,~E,~mass,~sum,env,suffix,cap,modulus_tail,next,first,fill,spent,occupied,residue,
      depth,at,value,prior,table,scope,capacity,fits,next_ok,pay({==}),known)

def Laws.codec_row_sweep_transfer_exact(D,add,E,mass,sum,env,suffix,cap,modulus_tail,allowed,row,source,change,fill,depth,at,prior,table,scope,capacity,fits,next_ok,known):
  match allowed:
    case False{}: unchanged(~D,~E,~mass,env,depth,at,prior,table,known)
    case True{}:
      Free.Row{_,_,full,seen,above} = row
      Sweep.State{active,+first,holes,residue} = source
      Sweep.Change{next,cells,debit,value} = change
      +occupied = Nat.add(cells,Free.flag(fill))
      +spent = Nat.add(Nat.add(holes,debit),Free.flag(Bool.and(first,Bool.not(fill))))
      +seen_above = Bool.or(above,Bool.or(first,Nat.is_lt(0n,active)))
      +geometry = Free.allows_row(1n+suffix,occupied,full,seen,seen_above)
      +affordable = Nat.is_le(spent,cap)
      land_if(~D,~add,~E,~mass,~sum,env,Bool.and(affordable,geometry),suffix,cap,modulus_tail,next,first,fill,spent,occupied,residue,
        depth,at,value,prior,table,scope,capacity,fits,next_ok,yes => E.and_left(affordable,geometry,yes),known)

def first_from_snapshot(~D: Data,~add: D -> D -> D,~E: Data,~mass: E -> D -> Nat,~sum: Laws.AdditiveAt(~D,~add,~E,~mass),+env: E,
  +suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+source: Sweep.State,+change: Sweep.Change<D>,+depth: Nat,+at: U32,+prior: Nat,
  -table: Array<D>,+scope: {Nat.is_le(depth,31n) == True{} : Bool},
  +capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),Bits.word_range(depth)) == True{} : Bool},
  +fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool},
  +next_ok: Laws.NextFits(~D,suffix,change),+known: Laws.At(~D,~E,~mass,env,depth,at,prior,table),
  view: View.Snapshot(D,table)) ->
  Laws.At(~D,~E,~mass,env,depth,at,Nat.add(prior,Laws.choices(suffix,cap,modulus_tail,row,source,Laws.numeric(~D,~E,~mass,env,change),at)),
    Sweep.transfer_first(~D,~add,Sweep.Limits{suffix,cap,1n+modulus_tail},row,source,change,table)):
  Free.Row{+zero,+one,_,_,_} = row
  (+tree,+same) = view
  -copy = View.build(D,tree)
  +limit : Sweep.Bounds = Sweep.Limits{suffix,cap,1n+modulus_tail}
  +empty = Laws.contribution(zero,suffix,cap,modulus_tail,row,source,Laws.numeric(~D,~E,~mass,env,change),False{},at)
  +filled = Laws.contribution(one,suffix,cap,modulus_tail,row,source,Laws.numeric(~D,~E,~mass,env,change),True{},at)
  known_copy : Laws.At(~D,~E,~mass,env,depth,at,prior,copy) = (%Equal.sym(Array<D>,copy,table,same) :
    Laws.At(~D,~E,~mass,env,depth,at,prior,_)
    known)
  %same : Laws.At(~D,~E,~mass,env,depth,at,Nat.add(prior,Nat.add(empty,filled)),Sweep.transfer_first(~D,~add,limit,row,source,change,_))
  %A.add_assoc(prior,empty,filled) : Laws.At(~D,~E,~mass,env,depth,at,_,Sweep.transfer_first(~D,~add,limit,row,source,change,copy))
  Laws.codec_row_sweep_transfer_exact(~D,~add,~E,~mass,~sum,env,suffix,cap,modulus_tail,one,row,source,change,True{},depth,at,Nat.add(prior,empty),
    Sweep.transfer(~D,~add,zero,limit,row,source,change,False{},View.build(D,tree)),scope,capacity,fits,next_ok,
    Laws.codec_row_sweep_transfer_exact(~D,~add,~E,~mass,~sum,env,suffix,cap,modulus_tail,zero,row,source,change,False{},depth,at,prior,
      View.build(D,tree),scope,capacity,fits,next_ok,known_copy))

def Laws.codec_row_sweep_transfer_first_exact(D,add,E,mass,sum,env,suffix,cap,modulus_tail,row,source,change,depth,at,prior,table,scope,capacity,fits,next_ok,known):
  first_from_snapshot(~D,~add,~E,~mass,~sum,env,suffix,cap,modulus_tail,row,source,change,depth,at,prior,table,scope,capacity,fits,next_ok,known,View.snapshot(D,table))
