import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecPacked.bend as Packed
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayUpdate.bend as View
import ./CodecArrayAddressLaws.bend as Address
import ./CodecHistogramLaws.bend as Histogram
import ./CodecArrayUpdateLaws.bend as ArrayModel
import ./CodecRowSweepGroups.bend as GroupsProof
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepTransfer.bend as TransferProof
import ./CodecRowSweepTransferLaws.bend as Transfer
import ./CodecRowSweepAdvanceLaws.bend as Laws

def keeps_entry(~D: Data,+index: Nat,+source: View.Tree<D>,
  found: View.ReadAt(D,View.build(D,source),ArrayModel.extent(D,View.build(D,source)),U32.from_nat(index))) ->
  {Array.get(D,View.build(D,source),U32.from_nat(index)) ==
    (View.build(D,source),Laws.coefficient(~D,source,index)) : Array<D> & D}:
  (+value,(exact,_)) = found
  -table = View.build(D,source)
  +at = U32.from_nat(index)
  %Equal.sym(Array<D> & D,Array.get(D,table,at),(table,value),exact) :
    {_ == (table,Pair.snd(Array<D>,D,_)) : Array<D> & D}
  {==}

def source_read(~D: Data,+index: Nat,+source: View.Tree<D>) ->
  {Array.get(D,View.build(D,source),U32.from_nat(index)) ==
    (View.build(D,source),Laws.coefficient(~D,source,index)) : Array<D> & D}:
  keeps_entry(~D,index,source,View.native_read_at_known_size(D,View.build(D,source),ArrayModel.extent(D,View.build(D,source)),
    U32.from_nat(index),View.size_matches(D,View.build(D,source))))

def advance_next(~D: Data,~add: D -> D -> D,~scale: Nat -> D -> D,~is_zero: D -> Bool,~E: Data,~mass: E -> D -> Nat,+env: E,
  +left: Nat,+index: Nat,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+source: View.Tree<D>,
  +depth: Nat,+at: U32,+prior: Nat,-target: Array<D>,
  result: Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(Nat.add(prior,Laws.source_term(~D,~is_zero,~E,~mass,env,index,suffix,cap,modulus_tail,row,source,at)),
    Laws.scan_count(~D,~is_zero,~E,~mass,env,left,1n+index,suffix,cap,modulus_tail,row,source,at)),
    Sweep.advance(~D,~add,~scale,~is_zero,left,1n+index,Sweep.Limits{suffix,cap,1n+modulus_tail},row,
      (View.build(D,source),Sweep.distribute(~D,~add,~scale,is_zero(Laws.coefficient(~D,source,index)),
      Laws.coefficient(~D,source,index),index,Sweep.Limits{suffix,cap,1n+modulus_tail},row,target))))) ->
  Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(prior,Laws.scan_count(~D,~is_zero,~E,~mass,env,1n+left,index,suffix,cap,modulus_tail,row,source,at)),
    Sweep.advance(~D,~add,~scale,~is_zero,1n+left,index,Sweep.Limits{suffix,cap,1n+modulus_tail},row,(View.build(D,source),target))):
  -before = View.build(D,source)
  +value = Laws.coefficient(~D,source,index)
  +limit : Sweep.Bounds = Sweep.Limits{suffix,cap,1n+modulus_tail}
  +head = Laws.source_term(~D,~is_zero,~E,~mass,env,index,suffix,cap,modulus_tail,row,source,at)
  +tail = Laws.scan_count(~D,~is_zero,~E,~mass,env,left,1n+index,suffix,cap,modulus_tail,row,source,at)
  -after = Sweep.advance(~D,~add,~scale,~is_zero,left,1n+index,limit,row,
    (before,Sweep.distribute(~D,~add,~scale,is_zero(value),value,index,limit,row,target)))
  %Equal.sym(Array<D> & D,Array.get(D,before,U32.from_nat(index)),(before,value),source_read(~D,index,source)) :
    Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(prior,Nat.add(head,tail)),Sweep.advance(~D,~add,~scale,~is_zero,left,1n+index,limit,row,
      Sweep.distribute_source(~D,~add,~scale,~is_zero,index,limit,row,_,target)))
  %A.add_assoc(prior,head,tail) : Transfer.At(~D,~E,~mass,env,depth,at,_,after)
  result

def scan_step(~D: Data,~add: D -> D -> D,~scale: Nat -> D -> D,~is_zero: D -> Bool,~E: Data,~mass: E -> D -> Nat,
  ~sum: Transfer.AdditiveAt(~D,~add,~E,~mass),~scaled: Groups.ScaledAt(~D,~scale,~E,~mass),+env: E,
  +left: Nat,+index: Nat,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+source: View.Tree<D>,
  +depth: Nat,+at: U32,+prior: Nat,-target: Array<D>,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},
  capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),Bits.word_range(depth)) == True{} : Bool},
  fits: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool},
  index_ok: {Nat.is_le(1n+index,Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail})) == True{} : Bool},
  known: Transfer.At(~D,~E,~mass,env,depth,at,prior,target),view: View.Snapshot(D,target),
  resume: @next: Array<D> -> @+count: Nat -> Transfer.At(~D,~E,~mass,env,depth,at,count,next) ->
    Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(count,Laws.scan_count(~D,~is_zero,~E,~mass,env,left,1n+index,suffix,cap,modulus_tail,row,source,at)),
      Sweep.advance(~D,~add,~scale,~is_zero,left,1n+index,Sweep.Limits{suffix,cap,1n+modulus_tail},row,(View.build(D,source),next)))) ->
  Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(prior,Laws.scan_count(~D,~is_zero,~E,~mass,env,1n+left,index,suffix,cap,modulus_tail,row,source,at)),
    Sweep.advance(~D,~add,~scale,~is_zero,1n+left,index,Sweep.Limits{suffix,cap,1n+modulus_tail},row,(View.build(D,source),target))):
  (+tree,+same) = view
  -copy = View.build(D,tree)
  +value = Laws.coefficient(~D,source,index)
  +count = Laws.source_term(~D,~is_zero,~E,~mass,env,index,suffix,cap,modulus_tail,row,source,at)
  known_copy : Transfer.At(~D,~E,~mass,env,depth,at,prior,copy) = (%Equal.sym(Array<D>,copy,target,same) :
    Transfer.At(~D,~E,~mass,env,depth,at,prior,_)
    known)
  %same : Transfer.At(~D,~E,~mass,env,depth,at,Nat.add(prior,Laws.scan_count(~D,~is_zero,~E,~mass,env,1n+left,index,suffix,cap,modulus_tail,row,source,at)),
    Sweep.advance(~D,~add,~scale,~is_zero,1n+left,index,Sweep.Limits{suffix,cap,1n+modulus_tail},row,(View.build(D,source),_)))
  advance_next(~D,~add,~scale,~is_zero,~E,~mass,env,left,index,suffix,cap,modulus_tail,row,source,depth,at,prior,copy,
    resume(Sweep.distribute(~D,~add,~scale,is_zero(value),value,index,Sweep.Limits{suffix,cap,1n+modulus_tail},row,View.build(D,tree)),
      Nat.add(prior,count),Groups.codec_row_sweep_distribute_exact(~D,~add,~scale,~E,~mass,~sum,~scaled,env,is_zero(value),value,
        index,suffix,cap,modulus_tail,row,depth,at,prior,View.build(D,tree),scope,capacity,fits,index_ok,known_copy)))

def Laws.codec_row_sweep_advance_exact(D,add,scale,is_zero,E,mass,sum,scaled,env,left,index,suffix,cap,modulus_tail,row,source,depth,at,prior,target,scope,capacity,fits,within,known):
  match left:
    case 0n: TransferProof.unchanged(~D,~E,~mass,env,depth,at,prior,target,known)
    case 1n++k:
      +size = Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail})
      +next_ok = GroupsProof.next_opening_fits(k,index,0n,size,within)
      scan_step(~D,~add,~scale,~is_zero,~E,~mass,~sum,~scaled,env,k,index,suffix,cap,modulus_tail,row,source,depth,at,prior,target,
        scope,capacity,fits,GroupsProof.opening_fits(k,1n+index,0n,size,next_ok),known,View.snapshot(D,target),
        next => count => ready => Laws.codec_row_sweep_advance_exact(~D,~add,~scale,~is_zero,~E,~mass,~sum,~scaled,env,k,1n+index,
          suffix,cap,modulus_tail,row,source,depth,at,count,next,scope,capacity,fits,next_ok,ready))

def fresh_observation(~D: Data,~E: Data,~mass: E -> D -> Nat,+env: E,+depth: Nat,+at: U32,+zero_value: D,zero: {mass(env,zero_value) == 0n : Nat}) ->
  Transfer.At(~D,~E,~mass,env,depth,at,0n,Array.new(D,depth,zero_value)):
  -table = Array.new(D,depth,zero_value)
  (Address.codec_array_allocate_depth(D,depth,zero_value),Equal.trans(Nat,Transfer.read(~D,~E,~mass,env,at,table),mass(env,zero_value),0n,
    TransferProof.read_value(~D,~E,~mass,env,at,table,zero_value,Histogram.codec_histogram_uniform_read(D,depth,zero_value,at)),zero))

def Laws.codec_row_sweep_fresh_layer_exact(D,add,scale,is_zero,lift,E,mass,sum,scaled,env,suffix,cap,modulus_tail,row,source,at,scope,capacity,fits,zero):
  +slots = Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail})
  +depth = Packed.slot_depth(slots)
  +amount = lift(0n)
  Laws.codec_row_sweep_advance_exact(~D,~add,~scale,~is_zero,~E,~mass,~sum,~scaled,env,slots,0n,suffix,cap,modulus_tail,row,source,depth,at,0n,
    Array.new(D,depth,amount),scope,capacity,fits,A.le_refl(slots),fresh_observation(~D,~E,~mass,env,depth,at,amount,zero))
