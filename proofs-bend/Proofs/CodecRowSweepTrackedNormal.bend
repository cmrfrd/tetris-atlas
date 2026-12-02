import Base
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecPacked.bend as Packed
import ./Arithmetic.bend as A
import ./CodecArrayAll.bend as ArrayProof
import ./CodecArrayAllLaws.bend as All
import ./CodecRowSweepAdvance.bend as AdvanceProof
import ./CodecRowSweepAdvanceLaws.bend as Advance
import ./CodecArrayUpdate.bend as View
import ./CodecBinomial.bend as BinomialProof
import ./CodecBinomialLaws.bend as Binomial
import ./CodecRowSweep.bend as SweepProof
import ./CodecRowSweepLaws.bend as SweepLaws
import ./CodecRowSweepGroups.bend as GroupProof
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepTrackedNormalLaws.bend as Laws

def amount(~D: Data,change: Sweep.Change<D>) -> D:
  Sweep.Change{_,_,_,value} = change
  value

def land(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~add: D -> D -> D,
  ~C: @+limit: Nat -> Data,~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit),
  +limit: Nat,+env: C(limit),allowed: Bool,+bounds: Sweep.Bounds,+active: Nat,+first: Bool,+holes: Nat,+cells: Nat,+residue: Nat,
  +value: D,table: Array<D>,prior: All.All(~D,~P,limit,table),valid: P(limit,value)) ->
  All.All(~D,~P,limit,Sweep.land(~D,~add,allowed,bounds,active,first,holes,cells,residue,value,table)):
  match allowed bounds:
    case False{} _: prior
    case True{} Sweep.Limits{+suffix,+cap,+modulus}:
      +to = Sweep.address(bounds,Sweep.State{active,first,holes,Nat.mod(Nat.add(residue,cells),modulus)})
      All.codec_array_all_add_mass(~D,~P,~add,limit,closed(limit,env),to,value,table,prior,valid)

def transfer(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~add: D -> D -> D,
  ~C: @+limit: Nat -> Data,~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit),+limit: Nat,+env: C(limit),
  allowed: Bool,+bounds: Sweep.Bounds,+row: Free.Row,+state: Sweep.State,+change: Sweep.Change<D>,+fill: Bool,
  table: Array<D>,prior: All.All(~D,~P,limit,table),valid: P(limit,amount(~D,change))) ->
  All.All(~D,~P,limit,Sweep.transfer(~D,~add,allowed,bounds,row,state,change,fill,table)):
  match allowed bounds row state change:
    case False{} _ _ _ _: prior
    case True{} Sweep.Limits{+suffix,+cap,+modulus} Free.Row{_,_,+full,+seen,+above}
      Sweep.State{+active,+first,+holes,+residue} Sweep.Change{+next,+cells,+debit,+value}:
      +spent = Nat.add(Nat.add(holes,debit),Free.flag(Bool.and(first,Bool.not(fill))))
      +occupied = Nat.add(cells,Free.flag(fill))
      +started = Bool.or(above,Bool.or(first,Nat.is_lt(0n,active)))
      +fits = Bool.and(Nat.is_le(spent,cap),Free.allows_row(1n+suffix,occupied,full,seen,started))
      land(~D,~P,~add,~C,~closed,limit,env,fits,bounds,next,Bool.or(first,fill),spent,occupied,residue,value,table,prior,valid)

def first_on_copy(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~add: D -> D -> D,
  ~C: @+limit: Nat -> Data,~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit),+limit: Nat,+env: C(limit),
  +bounds: Sweep.Bounds,+row: Free.Row,+state: Sweep.State,+change: Sweep.Change<D>,
  -table: Array<D>,prior: All.All(~D,~P,limit,table),+valid: P(limit,amount(~D,change)),
  view: View.Snapshot(D,table)) ->
  All.All(~D,~P,limit,Sweep.transfer_first(~D,~add,bounds,row,state,change,table)):
  Free.Row{+zero,+one,_,_,_} = row
  (+tree,+same) = view
  -copy = View.build(D,tree)
  %same : All.All(~D,~P,limit,Sweep.transfer_first(~D,~add,bounds,row,state,change,_))
  transfer(~D,~P,~add,~C,~closed,limit,env,one,bounds,row,state,change,True{},
    Sweep.transfer(~D,~add,zero,bounds,row,state,change,False{},View.build(D,tree)),
    transfer(~D,~P,~add,~C,~closed,limit,env,zero,bounds,row,state,change,False{},View.build(D,tree),
      ArrayProof.rewrite_table(~D,~P,limit,table,copy,Equal.sym(Array<D>,copy,table,same),prior),valid),valid)

def first_column(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~add: D -> D -> D,
  ~C: @+limit: Nat -> Data,~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit),+limit: Nat,+env: C(limit),
  +bounds: Sweep.Bounds,+row: Free.Row,+state: Sweep.State,+change: Sweep.Change<D>,
  table: Array<D>,prior: All.All(~D,~P,limit,table),valid: P(limit,amount(~D,change))) ->
  All.All(~D,~P,limit,Sweep.transfer_first(~D,~add,bounds,row,state,change,table)):
  first_on_copy(~D,~P,~add,~C,~closed,limit,env,bounds,row,state,change,table,prior,valid,View.snapshot(D,table))

def open_here(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~C: @+limit: Nat -> Data,~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit),~scaled: @+limit: Nat -> @+env: C(limit) -> Laws.ScaleClosed(~D,~P,~scale,limit),
  +limit: Nat,+env: C(limit),+left: Nat,+opened: Nat,+kept: Nat,+dropped: Nat,+value: D,
  +bounds: Sweep.Bounds,+row: Free.Row,+source: Sweep.State,
  table: Array<D>,prior: All.All(~D,~P,limit,table),good: P(limit,value),
  small: {Nat.is_le(Nat.add(opened,left),13n) == True{} : Bool}) ->
  All.All(~D,~P,limit,Sweep.transfer_first(~D,~add,bounds,row,source,
    Sweep.Change{Nat.add(Groups.active(source),opened),Nat.add(kept,opened),dropped,scale(Binomial.choices(opened,left),value)},table)):
  Sweep.State{_,_,_,_} = source
  +weight = Binomial.choices(opened,left)
  +change : Sweep.Change<D> = Sweep.Change{Nat.add(Groups.active(source),opened),Nat.add(kept,opened),dropped,scale(weight,value)}
  first_column(~D,~P,~add,~C,~closed,limit,env,bounds,row,source,change,table,prior,
    scaled(limit,env,weight,value,Binomial.codec_binomial_catalog_factor_bounded(opened,left,small),good))

def open_step(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~C: @+limit: Nat -> Data,~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit),~scaled: @+limit: Nat -> @+env: C(limit) -> Laws.ScaleClosed(~D,~P,~scale,limit),
  +limit: Nat,+env: C(limit),+k: Nat,+opened: Nat,+kept: Nat,+dropped: Nat,+value: D,
  +bounds: Sweep.Bounds,+row: Free.Row,+source: Sweep.State,
  -table: Array<D>,prior: All.All(~D,~P,limit,table),good: P(limit,value),
  small: {Nat.is_le(Nat.add(opened,1n+k),13n) == True{} : Bool},view: View.Snapshot(D,table),
  resume: @after: Array<D> -> All.All(~D,~P,limit,after) ->
    All.All(~D,~P,limit,Sweep.start_columns(~D,~add,~scale,k,1n+opened,Binomial.choices(1n+opened,k),
      kept,dropped,value,bounds,row,source,after))) ->
  All.All(~D,~P,limit,Sweep.start_columns(~D,~add,~scale,1n+k,opened,Binomial.choices(opened,1n+k),kept,dropped,value,bounds,row,source,table)):
  Sweep.State{+started,_,_,_} = source
  (+tree,+same) = view
  -copy = View.build(D,tree)
  +weight = Binomial.choices(opened,1n+k)
  +change : Sweep.Change<D> = Sweep.Change{Nat.add(started,opened),Nat.add(kept,opened),dropped,scale(weight,value)}
  -after = Sweep.transfer_first(~D,~add,bounds,row,source,change,copy)
  %same : All.All(~D,~P,limit,Sweep.start_columns(~D,~add,~scale,1n+k,opened,weight,kept,dropped,value,bounds,row,source,_))
  %Equal.sym(Nat,Factors.next_choose(weight,1n+k,opened),Binomial.choices(1n+opened,k),SweepLaws.codec_row_sweep_choose_exact(opened,k)) :
    All.All(~D,~P,limit,Sweep.start_columns(~D,~add,~scale,k,1n+opened,_,kept,dropped,value,bounds,row,source,after))
  resume(Sweep.transfer_first(~D,~add,bounds,row,source,change,View.build(D,tree)),
    open_here(~D,~P,~add,~scale,~C,~closed,~scaled,limit,env,1n+k,opened,kept,dropped,value,bounds,row,source,View.build(D,tree),
      ArrayProof.rewrite_table(~D,~P,limit,table,copy,Equal.sym(Array<D>,copy,table,same),prior),good,small))

def start(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~C: @+limit: Nat -> Data,~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit),~scaled: @+limit: Nat -> @+env: C(limit) -> Laws.ScaleClosed(~D,~P,~scale,limit),
  +limit: Nat,+env: C(limit),+left: Nat,+opened: Nat,+kept: Nat,+dropped: Nat,+value: D,
  +bounds: Sweep.Bounds,+row: Free.Row,+source: Sweep.State,
  table: Array<D>,prior: All.All(~D,~P,limit,table),+good: P(limit,value),
  +small: {Nat.is_le(Nat.add(opened,left),13n) == True{} : Bool}) ->
  All.All(~D,~P,limit,Sweep.start_columns(~D,~add,~scale,left,opened,Binomial.choices(opened,left),kept,dropped,value,bounds,row,source,table)):
  match left source:
    case 0n Sweep.State{_,_,_,_}:
      open_here(~D,~P,~add,~scale,~C,~closed,~scaled,limit,env,0n,opened,kept,dropped,value,bounds,row,source,table,prior,good,small)
    case 1n++k Sweep.State{_,_,_,_}:
      open_step(~D,~P,~add,~scale,~C,~closed,~scaled,limit,env,k,opened,kept,dropped,value,bounds,row,source,table,prior,good,small,
        View.snapshot(D,table),after => ready =>
          start(~D,~P,~add,~scale,~C,~closed,~scaled,limit,env,k,1n+opened,kept,dropped,value,bounds,row,source,after,ready,good,GroupProof.next_opening_fits(k,opened,0n,13n,small)))

def drop_factor(+active: Nat,+dropped: Nat,
  width: {Nat.is_le(active,13n) == True{} : Bool},drops: {Nat.is_le(dropped,active) == True{} : Bool}) ->
  {Nat.is_le(Binomial.choices(dropped,Nat.sub(active,dropped)),1716n) == True{} : Bool}:
  Binomial.codec_binomial_catalog_factor_bounded(dropped,Nat.sub(active,dropped),
    A.le_left(active,Nat.add(dropped,Nat.sub(active,dropped)),13n,
      Equal.sym(Nat,Nat.add(dropped,Nat.sub(active,dropped)),active,A.sub_partition(active,dropped,drops)),width))

def drop_here(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~C: @+limit: Nat -> Data,~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit),~scaled: @+limit: Nat -> @+env: C(limit) -> Laws.ScaleClosed(~D,~P,~scale,limit),
  +limit: Nat,+env: C(limit),+suffix: Nat,+cap: Nat,+modulus: Nat,+dropped: Nat,+value: D,+row: Free.Row,+source: Sweep.State,
  table: Array<D>,prior: All.All(~D,~P,limit,table),good: P(limit,value),
  +width: {Nat.is_le(suffix,13n) == True{} : Bool},+valid: {Nat.is_le(Groups.active(source),suffix) == True{} : Bool},
  drops: {Nat.is_le(dropped,Groups.active(source)) == True{} : Bool}) ->
  All.All(~D,~P,limit,Sweep.start_columns(~D,~add,~scale,Nat.sub(suffix,Groups.active(source)),0n,1n,Groups.keep(dropped,source),dropped,
    scale(Groups.drop_weight(dropped,source),value),Sweep.Limits{suffix,cap,modulus},row,source,table)):
  +active = Groups.active(source)
  +weight = Groups.drop_weight(dropped,source)
  +left = Nat.sub(suffix,active)
  start(~D,~P,~add,~scale,~C,~closed,~scaled,limit,env,left,0n,Groups.keep(dropped,source),dropped,scale(weight,value),
    Sweep.Limits{suffix,cap,modulus},row,source,table,prior,
    scaled(limit,env,weight,value,drop_factor(active,dropped,A.le_trans(active,suffix,13n,valid,width),drops),good),
    A.le_trans(left,suffix,13n,A.sub_le(suffix,active),width))

def drop_step(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~C: @+limit: Nat -> Data,~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit),~scaled: @+limit: Nat -> @+env: C(limit) -> Laws.ScaleClosed(~D,~P,~scale,limit),
  +limit: Nat,+env: C(limit),+k: Nat,+suffix: Nat,+cap: Nat,+modulus: Nat,+dropped: Nat,+value: D,+row: Free.Row,+source: Sweep.State,
  -table: Array<D>,prior: All.All(~D,~P,limit,table),good: P(limit,value),
  width: {Nat.is_le(suffix,13n) == True{} : Bool},valid: {Nat.is_le(Groups.active(source),suffix) == True{} : Bool},
  drops: {Nat.is_le(dropped,Groups.active(source)) == True{} : Bool},
  next: {Nat.is_le(1n+dropped,Groups.active(source)) == True{} : Bool},view: View.Snapshot(D,table),
  resume: @after: Array<D> -> All.All(~D,~P,limit,after) ->
    All.All(~D,~P,limit,Sweep.use_columns(~D,~add,~scale,k,1n+dropped,Groups.drop_weight(1n+dropped,source),
      value,Sweep.Limits{suffix,cap,modulus},row,source,after))) ->
  All.All(~D,~P,limit,Sweep.use_columns(~D,~add,~scale,1n+k,dropped,Groups.drop_weight(dropped,source),
    value,Sweep.Limits{suffix,cap,modulus},row,source,table)):
  Sweep.State{_,_,_,_} = source
  (+tree,+same) = view
  -copy = View.build(D,tree)
  +bound : Sweep.Bounds = Sweep.Limits{suffix,cap,modulus}
  +weight = Groups.drop_weight(dropped,source)
  +kept = Groups.keep(dropped,source)
  +left = Nat.sub(suffix,Groups.active(source))
  -after = Sweep.start_columns(~D,~add,~scale,left,0n,1n,kept,dropped,scale(weight,value),bound,row,source,copy)
  %same : All.All(~D,~P,limit,Sweep.use_columns(~D,~add,~scale,1n+k,dropped,weight,value,bound,row,source,_))
  %Equal.sym(Nat,Factors.next_choose(weight,kept,dropped),Groups.drop_weight(1n+dropped,source),GroupProof.next_drop_weight(dropped,source,next)) :
    All.All(~D,~P,limit,Sweep.use_columns(~D,~add,~scale,k,1n+dropped,_,value,bound,row,source,after))
  resume(Sweep.start_columns(~D,~add,~scale,left,0n,1n,kept,dropped,scale(weight,value),bound,row,source,View.build(D,tree)),
    drop_here(~D,~P,~add,~scale,~C,~closed,~scaled,limit,env,suffix,cap,modulus,dropped,value,row,source,
      View.build(D,tree),ArrayProof.rewrite_table(~D,~P,limit,table,copy,Equal.sym(Array<D>,copy,table,same),prior),good,width,valid,drops))

def use(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~C: @+limit: Nat -> Data,~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit),~scaled: @+limit: Nat -> @+env: C(limit) -> Laws.ScaleClosed(~D,~P,~scale,limit),
  +limit: Nat,+env: C(limit),+left: Nat,+suffix: Nat,+cap: Nat,+modulus: Nat,+dropped: Nat,+value: D,+row: Free.Row,+source: Sweep.State,
  table: Array<D>,prior: All.All(~D,~P,limit,table),+good: P(limit,value),
  +width: {Nat.is_le(suffix,13n) == True{} : Bool},+valid: {Nat.is_le(Groups.active(source),suffix) == True{} : Bool},
  +within: {Nat.is_le(Nat.add(dropped,left),Groups.active(source)) == True{} : Bool}) ->
  All.All(~D,~P,limit,Sweep.use_columns(~D,~add,~scale,left,dropped,Groups.drop_weight(dropped,source),
    value,Sweep.Limits{suffix,cap,modulus},row,source,table)):
  match left source:
    case 0n Sweep.State{_,_,_,_}:
      drop_here(~D,~P,~add,~scale,~C,~closed,~scaled,limit,env,suffix,cap,modulus,dropped,value,row,source,table,prior,good,width,valid,
        GroupProof.opening_fits(0n,dropped,0n,Groups.active(source),within))
    case 1n++k Sweep.State{+active,_,_,_}:
      +child = GroupProof.next_opening_fits(k,dropped,0n,active,within)
      drop_step(~D,~P,~add,~scale,~C,~closed,~scaled,limit,env,k,suffix,cap,modulus,dropped,value,row,source,table,prior,good,width,valid,
        GroupProof.opening_fits(1n+k,dropped,0n,active,within),GroupProof.opening_fits(k,1n+dropped,0n,active,child),View.snapshot(D,table),
        after => ready => use(~D,~P,~add,~scale,~C,~closed,~scaled,limit,env,k,suffix,cap,modulus,1n+dropped,value,row,source,after,ready,good,width,valid,child))

def distribute(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,
  ~C: @+limit: Nat -> Data,~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit),~scaled: @+limit: Nat -> @+env: C(limit) -> Laws.ScaleClosed(~D,~P,~scale,limit),
  +limit: Nat,+env: C(limit),empty: Bool,+value: D,+index: Nat,+suffix: Nat,+cap: Nat,+quota: Nat,+row: Free.Row,
  table: Array<D>,prior: All.All(~D,~P,limit,table),good: P(limit,value),
  width: {Nat.is_le(suffix,13n) == True{} : Bool},
  index_ok: {Nat.is_le(1n+index,Sweep.size(Sweep.Limits{suffix,cap,1n+quota})) == True{} : Bool}) ->
  All.All(~D,~P,limit,Sweep.distribute(~D,~add,~scale,empty,value,index,Sweep.Limits{suffix,cap,1n+quota},row,table)):
  match empty:
    case True{}: prior
    case False{}:
      +source = Groups.source_state(cap,quota,index)
      use(~D,~P,~add,~scale,~C,~closed,~scaled,limit,env,Sweep.room(cap,source),suffix,cap,1n+quota,0n,value,row,source,table,prior,good,width,
        GroupProof.active_from_bounds(suffix,cap,quota,source,SweepLaws.codec_row_sweep_recovered_state_bounded(suffix,cap,quota,index,index_ok)),
        GroupProof.drop_fits_active(cap,source))

def advance_step(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,~zero: D -> Bool,
  ~C: @+limit: Nat -> Data,~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit),~scaled: @+limit: Nat -> @+env: C(limit) -> Laws.ScaleClosed(~D,~P,~scale,limit),
  +limit: Nat,+env: C(limit),+k: Nat,+index: Nat,+suffix: Nat,+cap: Nat,+quota: Nat,+row: Free.Row,+tree: View.Tree<D>,
  -target: Array<D>,from: All.All(~D,~P,limit,View.build(D,tree)),prior: All.All(~D,~P,limit,target),
  width: {Nat.is_le(suffix,13n) == True{} : Bool},index_ok: {Nat.is_le(1n+index,Sweep.size(Sweep.Limits{suffix,cap,1n+quota})) == True{} : Bool},
  saved: View.Snapshot(D,target),
  resume: @after: Array<D> -> All.All(~D,~P,limit,after) ->
    All.All(~D,~P,limit,Sweep.advance(~D,~add,~scale,~zero,k,1n+index,Sweep.Limits{suffix,cap,1n+quota},row,(View.build(D,tree),after)))) ->
  All.All(~D,~P,limit,Sweep.advance(~D,~add,~scale,~zero,1n+k,index,Sweep.Limits{suffix,cap,1n+quota},row,(View.build(D,tree),target))):
  (+target_tree,+same) = saved
  -source = View.build(D,tree)
  -copy = View.build(D,target_tree)
  +value = Advance.coefficient(~D,tree,index)
  +bounds : Sweep.Bounds = Sweep.Limits{suffix,cap,1n+quota}
  +seen = AdvanceProof.source_read(~D,index,tree)
  %same : All.All(~D,~P,limit,Sweep.advance(~D,~add,~scale,~zero,1n+k,index,bounds,row,(source,_)))
  %Equal.sym(Array<D> & D,Array.get(D,source,U32.from_nat(index)),(source,value),seen) :
    All.All(~D,~P,limit,Sweep.advance(~D,~add,~scale,~zero,k,1n+index,bounds,row,
      Sweep.distribute_source(~D,~add,~scale,~zero,index,bounds,row,_,copy)))
  resume(Sweep.distribute(~D,~add,~scale,zero(value),value,index,bounds,row,View.build(D,target_tree)),
    distribute(~D,~P,~add,~scale,~C,~closed,~scaled,limit,env,zero(value),value,index,suffix,cap,quota,row,View.build(D,target_tree),
      ArrayProof.rewrite_table(~D,~P,limit,target,copy,Equal.sym(Array<D>,copy,target,same),prior),
      All.codec_array_all_read(~D,~P,View.build(D,tree),limit,U32.from_nat(index),value,from,seen),width,index_ok))

def advance(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,~zero: D -> Bool,
  ~C: @+limit: Nat -> Data,~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit),~scaled: @+limit: Nat -> @+env: C(limit) -> Laws.ScaleClosed(~D,~P,~scale,limit),
  +limit: Nat,+env: C(limit),+left: Nat,+index: Nat,+suffix: Nat,+cap: Nat,+quota: Nat,+row: Free.Row,+tree: View.Tree<D>,
  target: Array<D>,+from: All.All(~D,~P,limit,View.build(D,tree)),prior: All.All(~D,~P,limit,target),
  +width: {Nat.is_le(suffix,13n) == True{} : Bool},
  +span: {Nat.is_le(Nat.add(index,left),Sweep.size(Sweep.Limits{suffix,cap,1n+quota})) == True{} : Bool}) ->
  All.All(~D,~P,limit,Sweep.advance(~D,~add,~scale,~zero,left,index,Sweep.Limits{suffix,cap,1n+quota},row,(View.build(D,tree),target))):
  match left:
    case 0n: prior
    case 1n++k:
      +slots = Sweep.size(Sweep.Limits{suffix,cap,1n+quota})
      +child = GroupProof.next_opening_fits(k,index,0n,slots,span)
      advance_step(~D,~P,~add,~scale,~zero,~C,~closed,~scaled,limit,env,k,index,suffix,cap,quota,row,tree,target,from,prior,width,
        GroupProof.opening_fits(k,1n+index,0n,slots,child),View.snapshot(D,target),after => checked =>
          advance(~D,~P,~add,~scale,~zero,~C,~closed,~scaled,limit,env,k,1n+index,suffix,cap,quota,row,tree,after,from,checked,width,
            child))

def scan_step(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,~zero: D -> Bool,~lift: Nat -> D,
  ~C: @+limit: Nat -> Data,~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit),~scaled: @+limit: Nat -> @+env: C(limit) -> Laws.ScaleClosed(~D,~P,~scale,limit),
  +limit: Nat,+env: C(limit),+k: Nat,+suffix: Nat,+cap: Nat,+quota: Nat,+ones: U32,+zeros: U32,+common: U32,+occupied: U32,
  -table: Array<D>,prior: All.All(~D,~P,limit,table),zero_ok: P(limit,lift(0n)),
  width: {Nat.is_le(suffix,13n) == True{} : Bool},view: View.Snapshot(D,table),
  resume: @after: Array<D> -> All.All(~D,~P,limit,after) ->
    All.All(~D,~P,limit,Sweep.scan(~D,~add,~scale,~zero,~lift,k,Sweep.Limits{suffix,cap,1n+quota},ones,zeros,common,occupied,after))) ->
  All.All(~D,~P,limit,Sweep.scan(~D,~add,~scale,~zero,~lift,1n+k,Sweep.Limits{suffix,cap,1n+quota},ones,zeros,common,occupied,table)):
  (+tree,+same) = view
  -copy = View.build(D,tree)
  +bounds : Sweep.Bounds = Sweep.Limits{suffix,cap,1n+quota}
  +slots = Sweep.size(bounds)
  +depth = Packed.slot_depth(slots)
  +row = Free.row_masks(k,ones,zeros,common,occupied)
  %same : All.All(~D,~P,limit,Sweep.scan(~D,~add,~scale,~zero,~lift,1n+k,bounds,ones,zeros,common,occupied,_))
  resume(Sweep.advance(~D,~add,~scale,~zero,slots,0n,bounds,row,(View.build(D,tree),Array.new(D,depth,lift(0n)))),
    advance(~D,~P,~add,~scale,~zero,~C,~closed,~scaled,limit,env,slots,0n,suffix,cap,quota,row,tree,Array.new(D,depth,lift(0n)),
      ArrayProof.rewrite_table(~D,~P,limit,table,copy,Equal.sym(Array<D>,copy,table,same),prior),
      All.codec_array_all_uniform(~D,~P,depth,limit,lift(0n),zero_ok),width,A.le_refl(slots)))

def scan(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~add: D -> D -> D,~scale: Nat -> D -> D,~zero: D -> Bool,~lift: Nat -> D,
  ~C: @+limit: Nat -> Data,~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit),~scaled: @+limit: Nat -> @+env: C(limit) -> Laws.ScaleClosed(~D,~P,~scale,limit),
  +limit: Nat,+env: C(limit),+rows: Nat,+suffix: Nat,+cap: Nat,+quota: Nat,+ones: U32,+zeros: U32,+common: U32,+occupied: U32,
  table: Array<D>,prior: All.All(~D,~P,limit,table),+zero_ok: P(limit,lift(0n)),
  +width: {Nat.is_le(suffix,13n) == True{} : Bool}) ->
  All.All(~D,~P,limit,Sweep.scan(~D,~add,~scale,~zero,~lift,rows,Sweep.Limits{suffix,cap,1n+quota},ones,zeros,common,occupied,table)):
  match rows:
    case 0n: prior
    case 1n++k:
      scan_step(~D,~P,~add,~scale,~zero,~lift,~C,~closed,~scaled,limit,env,k,suffix,cap,quota,ones,zeros,common,occupied,table,prior,zero_ok,width,
        View.snapshot(D,table),after => checked =>
          scan(~D,~P,~add,~scale,~zero,~lift,~C,~closed,~scaled,limit,env,k,suffix,cap,quota,ones,zeros,common,occupied,after,checked,zero_ok,width))

def total(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~add: D -> D -> D,
  ~C: @+limit: Nat -> Data,~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit),
  +limit: Nat,+env: C(limit),+left: Nat,+stride: Nat,+index: Nat,+tree: View.Tree<D>,+value: D,
  +known: All.All(~D,~P,limit,View.build(D,tree)),prior: P(limit,value)) ->
  P(limit,Sweep.total(~D,~add,left,stride,index,Array.get(D,View.build(D,tree),U32.from_nat(index)),value)):
  match left:
    case 0n:
      -table = View.build(D,tree)
      +found = Advance.coefficient(~D,tree,index)
      +seen = AdvanceProof.source_read(~D,index,tree)
      %Equal.sym(Array<D> & D,Array.get(D,table,U32.from_nat(index)),(table,found),seen) :
        P(limit,Sweep.total(~D,~add,0n,stride,index,_,value))
      closed(limit,env,value,found,prior,
        All.codec_array_all_read(~D,~P,View.build(D,tree),limit,U32.from_nat(index),found,known,seen))
    case 1n++k:
      -table = View.build(D,tree)
      +found = Advance.coefficient(~D,tree,index)
      +seen = AdvanceProof.source_read(~D,index,tree)
      +valid = All.codec_array_all_read(~D,~P,View.build(D,tree),limit,U32.from_nat(index),found,known,seen)
      %Equal.sym(Array<D> & D,Array.get(D,table,U32.from_nat(index)),(table,found),seen) :
        P(limit,Sweep.total(~D,~add,1n+k,stride,index,_,value))
      total(~D,~P,~add,~C,~closed,limit,env,k,stride,Nat.add(index,stride),tree,add(value,found),known,
        closed(limit,env,value,found,prior,valid))

def finish_view(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~add: D -> D -> D,
  ~C: @+limit: Nat -> Data,~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit),
  +limit: Nat,+env: C(limit),+suffix: Nat,+cap: Nat,+quota: Nat,+need: Nat,-table: Array<D>,+zero: D,
  known: All.All(~D,~P,limit,table),valid: P(limit,zero),view: View.Snapshot(D,table)) ->
  P(limit,Sweep.finish(~D,~add,Sweep.Limits{suffix,cap,1n+quota},need,table,zero)):
  (+tree,+same) = view
  -copy = View.build(D,tree)
  %same : P(limit,Sweep.finish(~D,~add,Sweep.Limits{suffix,cap,1n+quota},need,_,zero))
  total(~D,~P,~add,~C,~closed,limit,env,Nat.sub(Nat.mul(Sweep.groups(suffix),1n+cap),1n),1n+quota,need,tree,zero,
    ArrayProof.rewrite_table(~D,~P,limit,table,copy,Equal.sym(Array<D>,copy,table,same),known),valid)

def finish(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~add: D -> D -> D,
  ~C: @+limit: Nat -> Data,~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit),
  +limit: Nat,+env: C(limit),+suffix: Nat,+cap: Nat,+quota: Nat,+need: Nat,table: Array<D>,zero: D,
  known: All.All(~D,~P,limit,table),valid: P(limit,zero)) ->
  P(limit,Sweep.finish(~D,~add,Sweep.Limits{suffix,cap,1n+quota},need,table,zero)):
  finish_view(~D,~P,~add,~C,~closed,limit,env,suffix,cap,quota,need,table,zero,known,valid,View.snapshot(D,table))

def Laws.codec_row_sweep_tracked_closed(D,P,add,scale,free_scale,zero,lift,C,closed,scaled,limit,env,
  rows,suffix,cap,quota,need,ones,zeros,common,occupied,zero_ok,one_ok,width):
  +bounds : Sweep.Bounds = Sweep.Limits{suffix,cap,1n+quota}
  +depth = Packed.slot_depth(Sweep.size(bounds))
  ready = All.codec_array_all_set(~D,~P,Array.new(D,depth,lift(0n)),limit,0,lift(1n),
    All.codec_array_all_uniform(~D,~P,depth,limit,lift(0n),zero_ok),one_ok)
  finish(~D,~P,~add,~C,~closed,limit,env,suffix,cap,quota,need,
    Sweep.scan(~D,~add,~scale,~zero,~lift,rows,bounds,ones,zeros,common,occupied,
      Array.set(D,Array.new(D,depth,lift(0n)),0,lift(1n))),lift(0n),
    scan(~D,~P,~add,~scale,~zero,~lift,~C,~closed,~scaled,limit,env,rows,suffix,cap,quota,ones,zeros,common,occupied,
      Array.set(D,Array.new(D,depth,lift(0n)),0,lift(1n)),ready,zero_ok,width),zero_ok)
