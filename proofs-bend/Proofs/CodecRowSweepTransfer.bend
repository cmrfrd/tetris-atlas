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

def unchanged(~D: Data,~mass: D -> Nat,+depth: Nat,+at: U32,+prior: Nat,-table: Array<D>,
  known: Laws.At(~D,~mass,depth,at,prior,table)) -> Laws.At(~D,~mass,depth,at,Nat.add(prior,0n),table):
  %Equal.sym(Nat,Nat.add(prior,0n),prior,A.add_zero(prior)) : Laws.At(~D,~mass,depth,at,_,table)
  known

def read_value(~D: Data,~mass: D -> Nat,+at: U32,-table: Array<D>,+value: D,
  exact: {Array.get(D,table,at) == (table,value) : Array<D> & D}) ->
  {Laws.read(~D,~mass,at,table) == mass(value) : Nat}:
  Equal.cong(Array<D> & D,Nat,entry => mass(Pair.snd(Array<D>,D,entry)),Array.get(D,table,at),(table,value),exact)

def add_if_hit(~D: Data,~add: D -> D -> D,~mass: D -> Nat,~sum: Laws.Additive(~D,~add,~mass),hit: Bool,+old: D,+value: D) ->
  {mass(Bool.pick(D,hit,add(old,value),old)) == Nat.add(mass(old),Bool.pick(Nat,hit,mass(value),0n)) : Nat}:
  match hit:
    case False{}: Equal.sym(Nat,Nat.add(mass(old),0n),mass(old),A.add_zero(mass(old)))
    case True{}: sum(old,value)

def from_observation(~D: Data,~add: D -> D -> D,~mass: D -> Nat,~sum: Laws.Additive(~D,~add,~mass),+at: U32,+hit: Bool,+value: D,
  +prior: Nat,-before: Array<D>,-after: Array<D>,known: {Laws.read(~D,~mass,at,before) == prior : Nat},
  receipt: Write.Observed(~D,~add,before,after,at,hit,value)) ->
  {Laws.read(~D,~mass,at,after) == Nat.add(prior,Bool.pick(Nat,hit,mass(value),0n)) : Nat}:
  (+old,(previous,updated)) = receipt
  -start = Laws.read(~D,~mass,at,before)
  +new = Bool.pick(D,hit,add(old,value),old)
  +delta = Bool.pick(Nat,hit,mass(value),0n)
  +observed = Equal.trans(Nat,mass(old),start,prior,Equal.sym(Nat,start,mass(old),read_value(~D,~mass,at,before,old,previous)),known)
  Equal.trans(Nat,Laws.read(~D,~mass,at,after),mass(new),Nat.add(prior,delta),read_value(~D,~mass,at,after,new,updated),
    Equal.trans(Nat,mass(new),Nat.add(mass(old),delta),Nat.add(prior,delta),add_if_hit(~D,~add,~mass,~sum,hit,old,value),
      Equal.cong(Nat,Nat,n => Nat.add(n,delta),mass(old),prior,observed)))

def update_read(~D: Data,~add: D -> D -> D,~mass: D -> Nat,~sum: Laws.Additive(~D,~add,~mass),
  +depth: Nat,+at: U32,+hit: Bool,+value: D,+prior: Nat,-before: Array<D>,-after: Array<D>,
  observed: {Laws.read(~D,~mass,at,before) == prior : Nat},
  update: Address.AtDepth(D,depth,after) & Write.Observed(~D,~add,before,after,at,hit,value)) ->
  Laws.At(~D,~mass,depth,at,Nat.add(prior,Bool.pick(Nat,hit,mass(value),0n)),after):
  (shape,receipt) = update
  (shape,from_observation(~D,~add,~mass,~sum,at,hit,value,prior,before,after,observed,receipt))

def proved_land(~D: Data,~add: D -> D -> D,~mass: D -> Nat,~sum: Laws.Additive(~D,~add,~mass),
  +suffix: Nat,+cap: Nat,+modulus_tail: Nat,+next: Nat,+first: Bool,+fill: Bool,+spent: Nat,+occupied: Nat,+residue: Nat,
  +depth: Nat,+at: U32,+value: D,+prior: Nat,table: Array<D>,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},
  capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),Bits.word_range(depth)) == True{} : Bool},
  fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool},
  next_ok: {Nat.is_le(next,suffix) == True{} : Bool},affordable: {Nat.is_le(spent,cap) == True{} : Bool},
  known: Laws.At(~D,~mass,depth,at,prior,table)) ->
  Laws.At(~D,~mass,depth,at,Nat.add(prior,Laws.credit(True{},Sweep.Limits{suffix,cap,1n+modulus_tail},
    Write.destination(modulus_tail,next,first,fill,spent,occupied,residue),at,mass(value))),
    Sweep.land(~D,~add,True{},Sweep.Limits{suffix,cap,1n+modulus_tail},next,Bool.or(first,fill),spent,occupied,residue,value,table)):
  (shape,observed) = known
  +limit : Sweep.Bounds = Sweep.Limits{suffix,cap,1n+modulus_tail}
  +state = Write.destination(modulus_tail,next,first,fill,spent,occupied,residue)
  -after = Sweep.land(~D,~add,True{},limit,next,Bool.or(first,fill),spent,occupied,residue,value,table)
  update_read(~D,~add,~mass,~sum,depth,at,Nat.is_eq(Sweep.slot(limit,state),U32.to_nat(at)),value,prior,table,after,observed,
    Write.codec_row_sweep_land_exact(~D,~add,suffix,cap,modulus_tail,next,first,fill,spent,occupied,residue,
      depth,at,value,table,shape,scope,capacity,fits,next_ok,affordable))

def land_if(~D: Data,~add: D -> D -> D,~mass: D -> Nat,~sum: Laws.Additive(~D,~add,~mass),
  +passes: Bool,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+next: Nat,+first: Bool,+fill: Bool,+spent: Nat,
  +occupied: Nat,+residue: Nat,+depth: Nat,+at: U32,+value: D,+prior: Nat,table: Array<D>,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},
  capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),Bits.word_range(depth)) == True{} : Bool},
  fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool},
  next_ok: {Nat.is_le(next,suffix) == True{} : Bool},
  pay: @_: {passes == True{} : Bool} -> {Nat.is_le(spent,cap) == True{} : Bool},
  known: Laws.At(~D,~mass,depth,at,prior,table)) ->
  Laws.At(~D,~mass,depth,at,Nat.add(prior,Laws.credit(passes,Sweep.Limits{suffix,cap,1n+modulus_tail},
    Write.destination(modulus_tail,next,first,fill,spent,occupied,residue),at,mass(value))),
    Sweep.land(~D,~add,passes,Sweep.Limits{suffix,cap,1n+modulus_tail},next,Bool.or(first,fill),spent,occupied,residue,value,table)):
  match passes:
    case False{}: unchanged(~D,~mass,depth,at,prior,table,known)
    case True{}: proved_land(~D,~add,~mass,~sum,suffix,cap,modulus_tail,next,first,fill,spent,occupied,residue,
      depth,at,value,prior,table,scope,capacity,fits,next_ok,pay({==}),known)

def Laws.codec_row_sweep_transfer_exact(D,add,mass,sum,suffix,cap,modulus_tail,allowed,row,source,change,fill,depth,at,prior,table,scope,capacity,fits,next_ok,known):
  match allowed:
    case False{}: unchanged(~D,~mass,depth,at,prior,table,known)
    case True{}:
      Free.Row{_,_,full,seen,above} = row
      Sweep.State{active,+first,holes,residue} = source
      Sweep.Change{next,cells,debit,value} = change
      +occupied = Nat.add(cells,Free.flag(fill))
      +spent = Nat.add(Nat.add(holes,debit),Free.flag(Bool.and(first,Bool.not(fill))))
      +seen_above = Bool.or(above,Bool.or(first,Nat.is_lt(0n,active)))
      +geometry = Free.allows_row(1n+suffix,occupied,full,seen,seen_above)
      +affordable = Nat.is_le(spent,cap)
      land_if(~D,~add,~mass,~sum,Bool.and(affordable,geometry),suffix,cap,modulus_tail,next,first,fill,spent,occupied,residue,
        depth,at,value,prior,table,scope,capacity,fits,next_ok,yes => E.and_left(affordable,geometry,yes),known)

def first_from_snapshot(~D: Data,~add: D -> D -> D,~mass: D -> Nat,~sum: Laws.Additive(~D,~add,~mass),
  +suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+source: Sweep.State,+change: Sweep.Change<D>,+depth: Nat,+at: U32,+prior: Nat,
  -table: Array<D>,+scope: {Nat.is_le(depth,31n) == True{} : Bool},
  +capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),Bits.word_range(depth)) == True{} : Bool},
  +fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool},
  +next_ok: Laws.NextFits(~D,suffix,change),+known: Laws.At(~D,~mass,depth,at,prior,table),
  view: View.Snapshot(D,table)) ->
  Laws.At(~D,~mass,depth,at,Nat.add(prior,Laws.choices(suffix,cap,modulus_tail,row,source,Laws.numeric(~D,~mass,change),at)),
    Sweep.transfer_first(~D,~add,Sweep.Limits{suffix,cap,1n+modulus_tail},row,source,change,table)):
  Free.Row{+zero,+one,_,_,_} = row
  (+tree,+same) = view
  -copy = View.build(D,tree)
  +limit : Sweep.Bounds = Sweep.Limits{suffix,cap,1n+modulus_tail}
  +empty = Laws.contribution(zero,suffix,cap,modulus_tail,row,source,Laws.numeric(~D,~mass,change),False{},at)
  +filled = Laws.contribution(one,suffix,cap,modulus_tail,row,source,Laws.numeric(~D,~mass,change),True{},at)
  known_copy : Laws.At(~D,~mass,depth,at,prior,copy) = (%Equal.sym(Array<D>,copy,table,same) :
    Laws.At(~D,~mass,depth,at,prior,_)
    known)
  %same : Laws.At(~D,~mass,depth,at,Nat.add(prior,Nat.add(empty,filled)),Sweep.transfer_first(~D,~add,limit,row,source,change,_))
  %A.add_assoc(prior,empty,filled) : Laws.At(~D,~mass,depth,at,_,Sweep.transfer_first(~D,~add,limit,row,source,change,copy))
  Laws.codec_row_sweep_transfer_exact(~D,~add,~mass,~sum,suffix,cap,modulus_tail,one,row,source,change,True{},depth,at,Nat.add(prior,empty),
    Sweep.transfer(~D,~add,zero,limit,row,source,change,False{},View.build(D,tree)),scope,capacity,fits,next_ok,
    Laws.codec_row_sweep_transfer_exact(~D,~add,~mass,~sum,suffix,cap,modulus_tail,zero,row,source,change,False{},depth,at,prior,
      View.build(D,tree),scope,capacity,fits,next_ok,known_copy))

def Laws.codec_row_sweep_transfer_first_exact(D,add,mass,sum,suffix,cap,modulus_tail,row,source,change,depth,at,prior,table,scope,capacity,fits,next_ok,known):
  first_from_snapshot(~D,~add,~mass,~sum,suffix,cap,modulus_tail,row,source,change,depth,at,prior,table,scope,capacity,fits,next_ok,known,View.snapshot(D,table))
