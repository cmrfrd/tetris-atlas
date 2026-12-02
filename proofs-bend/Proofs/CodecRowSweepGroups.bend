import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecFactors.bend as Factors
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecBinomialLaws.bend as Binomial
import ./CodecArrayUpdate.bend as View
import ./CodecRowSweepLaws.bend as Bounds
import ./CodecRowSweepTransfer.bend as TransferProof
import ./CodecRowSweepTransferLaws.bend as Transfer
import ./CodecRowSweepGroupsLaws.bend as Laws

def opening_fits(+left: Nat,+opened: Nat,+active: Nat,+suffix: Nat,
  within: {Nat.is_le(Nat.add(active,Nat.add(opened,left)),suffix) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(active,opened),suffix) == True{} : Bool}:
  +current = Nat.add(active,opened)
  +limit = Nat.add(active,Nat.add(opened,left))
  +less = A.add_left(opened,0n,left,A.zero_le(left))
  +at_most = A.le_left(Nat.add(opened,0n),opened,Nat.add(opened,left),A.add_zero(opened),less)
  A.le_trans(current,limit,suffix,A.add_left(active,opened,Nat.add(opened,left),at_most),within)

def next_opening_fits(+left: Nat,+opened: Nat,+active: Nat,+suffix: Nat,
  within: {Nat.is_le(Nat.add(active,Nat.add(opened,1n+left)),suffix) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(active,Nat.add(1n+opened,left)),suffix) == True{} : Bool}:
  %A.add_succ(opened,left) : {Nat.is_le(Nat.add(active,_),suffix) == True{} : Bool}
  within

def open_group(~D: Data,~add: D -> D -> D,~scale: Nat -> D -> D,~E: Data,~mass: E -> D -> Nat,
  ~sum: Transfer.AdditiveAt(~D,~add,~E,~mass),~scaled: Laws.ScaledAt(~D,~scale,~E,~mass),+env: E,
  +left: Nat,+opened: Nat,+kept: Nat,+dropped: Nat,+amount: D,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,
  +row: Free.Row,+source: Sweep.State,+depth: Nat,+at: U32,+prior: Nat,table: Array<D>,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},
  capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),Bits.word_range(depth)) == True{} : Bool},
  fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool},
  within: {Nat.is_le(Nat.add(Laws.active(source),Nat.add(opened,left)),suffix) == True{} : Bool},
  known: Transfer.At(~D,~E,~mass,env,depth,at,prior,table)) ->
  Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(prior,Laws.open_contribution(left,opened,kept,dropped,mass(env,amount),suffix,cap,modulus_tail,row,source,at)),
    Sweep.transfer_first(~D,~add,Sweep.Limits{suffix,cap,1n+modulus_tail},row,source,
      Laws.opened_group(~D,opened,kept,dropped,scale(Binomial.choices(opened,left),amount),source),table)):
  +weight = Binomial.choices(opened,left)
  +value = scale(weight,amount)
  +change = Laws.opened_group(~D,opened,kept,dropped,value,source)
  -after = Sweep.transfer_first(~D,~add,Sweep.Limits{suffix,cap,1n+modulus_tail},row,source,change,table)
  %scaled(env,weight,amount) : Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(prior,
    Transfer.choices(suffix,cap,modulus_tail,row,source,Laws.opened_group(~Nat,opened,kept,dropped,_,source),at)),after)
  Transfer.codec_row_sweep_transfer_first_exact(~D,~add,~E,~mass,~sum,env,suffix,cap,modulus_tail,row,source,change,depth,at,prior,table,
    scope,capacity,fits,opening_fits(left,opened,Laws.active(source),suffix,within),known)

def next_openings(~D: Data,~add: D -> D -> D,~scale: Nat -> D -> D,~E: Data,~mass: E -> D -> Nat,
  ~sum: Transfer.AdditiveAt(~D,~add,~E,~mass),~scaled: Laws.ScaledAt(~D,~scale,~E,~mass),+env: E,
  +left: Nat,+opened: Nat,+kept: Nat,+dropped: Nat,+amount: D,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,
  +row: Free.Row,+source: Sweep.State,+depth: Nat,+at: U32,+prior: Nat,-table: Array<D>,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},
  +capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),Bits.word_range(depth)) == True{} : Bool},
  +fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool},
  +within: {Nat.is_le(Nat.add(Laws.active(source),Nat.add(opened,1n+left)),suffix) == True{} : Bool},
  known: Transfer.At(~D,~E,~mass,env,depth,at,prior,table),view: View.Snapshot(D,table),
  resume: @after: Array<D> -> @+count: Nat -> Transfer.At(~D,~E,~mass,env,depth,at,count,after) ->
    Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(count,Laws.open_count(left,1n+opened,kept,dropped,mass(env,amount),suffix,cap,modulus_tail,row,source,at)),
      Sweep.start_columns(~D,~add,~scale,left,1n+opened,Binomial.choices(1n+opened,left),kept,dropped,amount,
        Sweep.Limits{suffix,cap,1n+modulus_tail},row,source,after))) ->
  Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(prior,Laws.open_count(1n+left,opened,kept,dropped,mass(env,amount),suffix,cap,modulus_tail,row,source,at)),
    Sweep.start_columns(~D,~add,~scale,1n+left,opened,Binomial.choices(opened,1n+left),kept,dropped,amount,
      Sweep.Limits{suffix,cap,1n+modulus_tail},row,source,table)):
  Sweep.State{+active,+first,+holes,+residue} = source
  (+tree,+same) = view
  -copy = View.build(D,tree)
  +limit : Sweep.Bounds = Sweep.Limits{suffix,cap,1n+modulus_tail}
  +weight = Binomial.choices(opened,1n+left)
  +change = Laws.opened_group(~D,opened,kept,dropped,scale(weight,amount),source)
  +head = Laws.open_contribution(1n+left,opened,kept,dropped,mass(env,amount),suffix,cap,modulus_tail,row,source,at)
  +tail = Laws.open_count(left,1n+opened,kept,dropped,mass(env,amount),suffix,cap,modulus_tail,row,source,at)
  -after = Sweep.transfer_first(~D,~add,limit,row,source,change,copy)
  known_copy : Transfer.At(~D,~E,~mass,env,depth,at,prior,copy) = (%Equal.sym(Array<D>,copy,table,same) :
    Transfer.At(~D,~E,~mass,env,depth,at,prior,_)
    known)
  %same : Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(prior,Nat.add(head,tail)),
    Sweep.start_columns(~D,~add,~scale,1n+left,opened,weight,kept,dropped,amount,limit,row,source,_))
  %Equal.sym(Nat,Factors.next_choose(weight,1n+left,opened),Binomial.choices(1n+opened,left),
    Bounds.codec_row_sweep_choose_exact(opened,left)) :
    Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(prior,Nat.add(head,tail)),
      Sweep.start_columns(~D,~add,~scale,left,1n+opened,_,kept,dropped,amount,limit,row,source,after))
  %A.add_assoc(prior,head,tail) : Transfer.At(~D,~E,~mass,env,depth,at,_,
    Sweep.start_columns(~D,~add,~scale,left,1n+opened,Binomial.choices(1n+opened,left),kept,dropped,amount,limit,row,source,after))
  resume(Sweep.transfer_first(~D,~add,limit,row,source,change,View.build(D,tree)),Nat.add(prior,head),
    open_group(~D,~add,~scale,~E,~mass,~sum,~scaled,env,1n+left,opened,kept,dropped,amount,suffix,cap,modulus_tail,row,source,
      depth,at,prior,View.build(D,tree),scope,capacity,fits,within,known_copy))

def Laws.codec_row_sweep_start_columns_exact(D,add,scale,E,mass,sum,scaled,env,left,opened,kept,dropped,amount,suffix,cap,modulus_tail,row,source,depth,at,prior,table,scope,capacity,fits,within,known):
  match left source:
    case 0n Sweep.State{active,first,holes,residue}:
      open_group(~D,~add,~scale,~E,~mass,~sum,~scaled,env,0n,opened,kept,dropped,amount,suffix,cap,modulus_tail,row,source,
        depth,at,prior,table,scope,capacity,fits,within,known)
    case 1n++k Sweep.State{+active,+first,+holes,+residue}:
      next_openings(~D,~add,~scale,~E,~mass,~sum,~scaled,env,k,opened,kept,dropped,amount,suffix,cap,modulus_tail,row,source,
        depth,at,prior,table,scope,capacity,fits,within,known,View.snapshot(D,table),after => count => checked =>
          Laws.codec_row_sweep_start_columns_exact(~D,~add,~scale,~E,~mass,~sum,~scaled,env,k,1n+opened,kept,dropped,amount,suffix,cap,modulus_tail,
            row,source,depth,at,count,after,scope,capacity,fits,next_opening_fits(k,opened,active,suffix,within),checked))

def one_less_kept(+active: Nat,+dropped: Nat,before: {Nat.is_le(1n+dropped,active) == True{} : Bool}) ->
  {Nat.sub(active,dropped) == 1n+Nat.sub(active,1n+dropped) : Nat}:
  match active dropped:
    case 0n d: Empty.absurd({Nat.sub(0n,d) == 1n+Nat.sub(0n,1n+d) : Nat},A.false_true(before))
    case 1n+a 0n:
      Equal.cong(Nat,Nat,n => 1n+n,a,Nat.sub(a,0n),Equal.sym(Nat,Nat.sub(a,0n),a,A.sub_zero(a)))
    case 1n+a 1n+d: one_less_kept(a,d,before)

def next_drop_weight(+dropped: Nat,+source: Sweep.State,fits: {Nat.is_le(1n+dropped,Laws.active(source)) == True{} : Bool}) ->
  {Factors.next_choose(Laws.drop_weight(dropped,source),Laws.keep(dropped,source),dropped) ==
    Laws.drop_weight(1n+dropped,source) : Nat}:
  +next = Laws.keep(1n+dropped,source)
  %Equal.sym(Nat,Laws.keep(dropped,source),1n+next,one_less_kept(Laws.active(source),dropped,fits)) :
    {Factors.next_choose(Binomial.choices(dropped,_),_,dropped) == Binomial.choices(1n+dropped,next) : Nat}
  Bounds.codec_row_sweep_choose_exact(dropped,next)

def unopened_bound(+suffix: Nat,+active: Nat,within: {Nat.is_le(active,suffix) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(active,Nat.sub(suffix,active)),suffix) == True{} : Bool}:
  +sum = Nat.add(active,Nat.sub(suffix,active))
  A.le_right(sum,sum,suffix,A.sub_partition(suffix,active,within),A.le_refl(sum))

def drop_group(~D: Data,~add: D -> D -> D,~scale: Nat -> D -> D,~E: Data,~mass: E -> D -> Nat,
  ~sum: Transfer.AdditiveAt(~D,~add,~E,~mass),~scaled: Laws.ScaledAt(~D,~scale,~E,~mass),+env: E,
  +dropped: Nat,+amount: D,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,
  +row: Free.Row,+source: Sweep.State,+depth: Nat,+at: U32,+prior: Nat,table: Array<D>,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},
  capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),Bits.word_range(depth)) == True{} : Bool},
  fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool},
  active_ok: {Nat.is_le(Laws.active(source),suffix) == True{} : Bool},
  known: Transfer.At(~D,~E,~mass,env,depth,at,prior,table)) ->
  Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(prior,Laws.drop_contribution(dropped,mass(env,amount),suffix,cap,modulus_tail,row,source,at)),
    Sweep.start_columns(~D,~add,~scale,Nat.sub(suffix,Laws.active(source)),0n,1n,Laws.keep(dropped,source),dropped,
      scale(Laws.drop_weight(dropped,source),amount),Sweep.Limits{suffix,cap,1n+modulus_tail},row,source,table)):
  +left = Nat.sub(suffix,Laws.active(source))
  +kept = Laws.keep(dropped,source)
  +weight = Laws.drop_weight(dropped,source)
  +value = scale(weight,amount)
  -after = Sweep.start_columns(~D,~add,~scale,left,0n,1n,kept,dropped,value,Sweep.Limits{suffix,cap,1n+modulus_tail},row,source,table)
  %scaled(env,weight,amount) : Transfer.At(~D,~E,~mass,env,depth,at,
    Nat.add(prior,Laws.open_count(left,0n,kept,dropped,_,suffix,cap,modulus_tail,row,source,at)),after)
  Laws.codec_row_sweep_start_columns_exact(~D,~add,~scale,~E,~mass,~sum,~scaled,env,left,0n,kept,dropped,value,suffix,cap,modulus_tail,row,
    source,depth,at,prior,table,scope,capacity,fits,unopened_bound(suffix,Laws.active(source),active_ok),known)

def next_drops(~D: Data,~add: D -> D -> D,~scale: Nat -> D -> D,~E: Data,~mass: E -> D -> Nat,
  ~sum: Transfer.AdditiveAt(~D,~add,~E,~mass),~scaled: Laws.ScaledAt(~D,~scale,~E,~mass),+env: E,
  +left: Nat,+dropped: Nat,+amount: D,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,
  +row: Free.Row,+source: Sweep.State,+depth: Nat,+at: U32,+prior: Nat,-table: Array<D>,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},
  +capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),Bits.word_range(depth)) == True{} : Bool},
  +fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool},
  active_ok: {Nat.is_le(Laws.active(source),suffix) == True{} : Bool},
  drop_ok: {Nat.is_le(1n+dropped,Laws.active(source)) == True{} : Bool},
  known: Transfer.At(~D,~E,~mass,env,depth,at,prior,table),view: View.Snapshot(D,table),
  resume: @after: Array<D> -> @+count: Nat -> Transfer.At(~D,~E,~mass,env,depth,at,count,after) ->
    Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(count,Laws.drop_count(left,1n+dropped,mass(env,amount),suffix,cap,modulus_tail,row,source,at)),
      Sweep.use_columns(~D,~add,~scale,left,1n+dropped,Laws.drop_weight(1n+dropped,source),amount,
        Sweep.Limits{suffix,cap,1n+modulus_tail},row,source,after))) ->
  Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(prior,Laws.drop_count(1n+left,dropped,mass(env,amount),suffix,cap,modulus_tail,row,source,at)),
    Sweep.use_columns(~D,~add,~scale,1n+left,dropped,Laws.drop_weight(dropped,source),amount,
      Sweep.Limits{suffix,cap,1n+modulus_tail},row,source,table)):
  Sweep.State{+active,+first,+holes,+residue} = source
  (+tree,+same) = view
  -copy = View.build(D,tree)
  +limit : Sweep.Bounds = Sweep.Limits{suffix,cap,1n+modulus_tail}
  +unopened = Nat.sub(suffix,active)
  +kept = Laws.keep(dropped,source)
  +weight = Laws.drop_weight(dropped,source)
  +value = scale(weight,amount)
  +head = Laws.drop_contribution(dropped,mass(env,amount),suffix,cap,modulus_tail,row,source,at)
  +tail = Laws.drop_count(left,1n+dropped,mass(env,amount),suffix,cap,modulus_tail,row,source,at)
  -after = Sweep.start_columns(~D,~add,~scale,unopened,0n,1n,kept,dropped,value,limit,row,source,copy)
  known_copy : Transfer.At(~D,~E,~mass,env,depth,at,prior,copy) = (%Equal.sym(Array<D>,copy,table,same) :
    Transfer.At(~D,~E,~mass,env,depth,at,prior,_)
    known)
  %same : Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(prior,Nat.add(head,tail)),
    Sweep.use_columns(~D,~add,~scale,1n+left,dropped,weight,amount,limit,row,source,_))
  %Equal.sym(Nat,Factors.next_choose(weight,kept,dropped),Laws.drop_weight(1n+dropped,source),next_drop_weight(dropped,source,drop_ok)) :
    Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(prior,Nat.add(head,tail)),
      Sweep.use_columns(~D,~add,~scale,left,1n+dropped,_,amount,limit,row,source,after))
  %A.add_assoc(prior,head,tail) : Transfer.At(~D,~E,~mass,env,depth,at,_,
    Sweep.use_columns(~D,~add,~scale,left,1n+dropped,Laws.drop_weight(1n+dropped,source),amount,limit,row,source,after))
  resume(Sweep.start_columns(~D,~add,~scale,unopened,0n,1n,kept,dropped,value,limit,row,source,View.build(D,tree)),Nat.add(prior,head),
    drop_group(~D,~add,~scale,~E,~mass,~sum,~scaled,env,dropped,amount,suffix,cap,modulus_tail,row,source,depth,at,prior,View.build(D,tree),
      scope,capacity,fits,active_ok,known_copy))

def Laws.codec_row_sweep_use_columns_exact(D,add,scale,E,mass,sum,scaled,env,left,dropped,amount,suffix,cap,modulus_tail,row,source,depth,at,prior,table,scope,capacity,fits,active_ok,within,known):
  match left source:
    case 0n Sweep.State{active,first,holes,residue}:
      drop_group(~D,~add,~scale,~E,~mass,~sum,~scaled,env,dropped,amount,suffix,cap,modulus_tail,row,source,
        depth,at,prior,table,scope,capacity,fits,active_ok,known)
    case 1n++k Sweep.State{+active,+first,+holes,+residue}:
      +next_bound = next_opening_fits(k,dropped,0n,active,within)
      next_drops(~D,~add,~scale,~E,~mass,~sum,~scaled,env,k,dropped,amount,suffix,cap,modulus_tail,row,source,
        depth,at,prior,table,scope,capacity,fits,active_ok,opening_fits(k,1n+dropped,0n,active,next_bound),known,View.snapshot(D,table),
        after => count => checked =>
          Laws.codec_row_sweep_use_columns_exact(~D,~add,~scale,~E,~mass,~sum,~scaled,env,k,1n+dropped,amount,suffix,cap,modulus_tail,
            row,source,depth,at,count,after,scope,capacity,fits,active_ok,next_bound,checked))

def drop_fits_active(+cap: Nat,source: Sweep.State) ->
  {Nat.is_le(Sweep.room(cap,source),Laws.active(source)) == True{} : Bool}:
  Sweep.State{+active,_,holes,_} = source
  A.min_le_l(active,Nat.sub(cap,holes))

def active_from_bounds(+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+source: Sweep.State,decoded: Bounds.decoded_bounds(suffix,cap,modulus_tail,source)) ->
  {Nat.is_le(Laws.active(source),suffix) == True{} : Bool}:
  Sweep.State{active,first,holes,residue} = source
  (within,_) = decoded
  within

def Laws.codec_row_sweep_distribute_exact(D,add,scale,E,mass,sum,scaled,env,empty,value,index,suffix,cap,modulus_tail,row,depth,at,prior,table,scope,capacity,fits,index_ok,known):
  match empty:
    case True{}: TransferProof.unchanged(~D,~E,~mass,env,depth,at,prior,table,known)
    case False{}:
      +source = Laws.source_state(cap,modulus_tail,index)
      Laws.codec_row_sweep_use_columns_exact(~D,~add,~scale,~E,~mass,~sum,~scaled,env,Sweep.room(cap,source),0n,value,suffix,cap,modulus_tail,
        row,source,depth,at,prior,table,scope,capacity,fits,
        active_from_bounds(suffix,cap,modulus_tail,source,Bounds.codec_row_sweep_recovered_state_bounded(suffix,cap,modulus_tail,index,index_ok)),
        drop_fits_active(cap,source),known)

def room_from_bounds(+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+dropped: Nat,+source: Sweep.State,
  decoded: Bounds.decoded_bounds(suffix,cap,modulus_tail,source)) ->
  {Nat.is_le(dropped,Sweep.room(cap,source)) == Laws.affordable_drop(cap,dropped,source) : Bool}:
  Sweep.State{active,first,holes,residue} = source
  (_,(within,_)) = decoded
  Bounds.codec_row_sweep_room_exact(cap,active,first,holes,residue,dropped,within)

def Laws.codec_row_sweep_source_room_exact(suffix,cap,modulus_tail,index,dropped,in_range):
  room_from_bounds(suffix,cap,modulus_tail,dropped,Laws.source_state(cap,modulus_tail,index),
    Bounds.codec_row_sweep_recovered_state_bounded(suffix,cap,modulus_tail,index,in_range))
