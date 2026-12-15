import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecArrayUpdate.bend as U
import ./CodecArrayUpdateLaws.bend as Update
import ./CodecHistogram.bend as Native
import ./CodecHistogramLaws.bend as Hist
import ./CodecArrayAllLaws.bend as Laws

def Laws.codec_array_all_uniform(T, P, depth, limit, value, checked):
  match depth:
    case 0n: checked
    case 1n++k: (Laws.codec_array_all_uniform(~T,~P,k,limit,value,checked),Laws.codec_array_all_uniform(~T,~P,k,limit,value,checked))

def model_edit(~T: Data,~P: @+limit: Nat -> @+value: T -> Data,
  table: Array<T>,+limit: Nat,+width: U32,+index: U32,+value: T,+side: Bool,
  prior: Laws.All(~T,~P,limit,table),fresh: P(limit,value)) ->
  Laws.All(~T,~P,limit,Hist.edit_go(~T,~(_ => new => new),table,width,index,value,side)):
  match table side:
    case ALeaf{_} _: fresh
    case ANode{left,right} True{}:
      (left_ok,right_ok) = prior
      +half = U32.shr(width)
      (model_edit(~T,~P,left,limit,half,index,value,U32.is_lt(index,U32.shr(half)),left_ok,fresh),right_ok)
    case ANode{left,right} False{}:
      (left_ok,right_ok) = prior
      +half = U32.shr(width)
      +loc = U32.sub(index,half)
      (left_ok,model_edit(~T,~P,right,limit,half,loc,value,U32.is_lt(loc,U32.shr(half)),right_ok,fresh))

def rewrite_table(~T: Data,~P: @+limit: Nat -> @+value: T -> Data,
  +limit: Nat,-before: Array<T>,-after: Array<T>,same: {before == after : Array<T>},known: Laws.All(~T,~P,limit,before)) -> Laws.All(~T,~P,limit,after):
  %same : Laws.All(~T,~P,limit,_)
  known

def on_edit(~T: Data,~P: @+limit: Nat -> @+value: T -> Data,
  +tree: U.Tree<T>,+limit: Nat,+index: U32,+value: T,prior: Laws.All(~T,~P,limit,U.build(T,tree)),fresh: P(limit,value)) ->
  Laws.All(~T,~P,limit,Array.set(T,U.build(T,tree),index,value)):
  +width = Update.extent(T,U.build(T,tree))
  -table = U.build(T,tree)
  -changed = Array.set(T,table,index,value)
  -model = U.updated(~T,~(_ => new => new),table,width,index,value)
  same = U.stored(~T,table,width,index,value,U.size_matches(T,U.build(T,tree)),
    Hist.codec_histogram_deposit_exact(~T,~(_ => new => new),index,value,U.build(T,tree)))
  rewrite_table(~T,~P,limit,model,changed,Equal.sym(Array<T>,changed,model,same),
    model_edit(~T,~P,U.build(T,tree),limit,width,Hist.address(width,index),value,Hist.left_of(width,index),prior,fresh))

def after_edit(~T: Data,~P: @+limit: Nat -> @+value: T -> Data,
  -table: Array<T>,+limit: Nat,+index: U32,+value: T,prior: Laws.All(~T,~P,limit,table),fresh: P(limit,value),view: U.Snapshot(T,table)) ->
  Laws.All(~T,~P,limit,Array.set(T,table,index,value)):
  (+tree,+same) = view
  %same : Laws.All(~T,~P,limit,Array.set(T,_,index,value))
  on_edit(~T,~P,tree,limit,index,value,
    rewrite_table(~T,~P,limit,table,U.build(T,tree),Equal.sym(Array<T>,U.build(T,tree),table,same),prior),fresh)

def Laws.codec_array_all_set(T, P, table, limit, index, value, prior, fresh):
  after_edit(~T,~P,table,limit,index,value,prior,fresh,U.snapshot(T,table))

def model_read(~T: Data,~P: @+limit: Nat -> @+value: T -> Data,
  table: Array<T>,+limit: Nat,+width: U32,+index: U32,+side: Bool,prior: Laws.All(~T,~P,limit,table)) ->
  P(limit,Update.value_at(T,table,width,index,side)):
  match table side:
    case ALeaf{_} _: prior
    case ANode{left,_} True{}:
      (selected,_) = prior
      +half = U32.shr(width)
      model_read(~T,~P,left,limit,half,index,U32.is_lt(index,U32.shr(half)),selected)
    case ANode{_,right} False{}:
      (_,selected) = prior
      +half = U32.shr(width)
      +loc = U32.sub(index,half)
      model_read(~T,~P,right,limit,half,loc,U32.is_lt(loc,U32.shr(half)),selected)

def rewrite_value(~T: Data,~P: @+limit: Nat -> @+value: T -> Data,
  +limit: Nat,+before: T,+after: T,same: {before == after : T},known: P(limit,before)) -> P(limit,after):
  %same : P(limit,_)
  known

def read_known(~T: Data,~P: @+limit: Nat -> @+value: T -> Data,
  +tree: U.Tree<T>,+limit: Nat,+index: U32,+wanted: T,
  prior: Laws.All(~T,~P,limit,U.build(T,tree)),
  seen: {Array.get(T,U.build(T,tree),index) == (U.build(T,tree),wanted) : Array<T> & T},
  found: U.ReadAt(T,U.build(T,tree),Update.extent(T,U.build(T,tree)),index)) -> P(limit,wanted):
  (+known,(exact,model)) = found
  -table = U.build(T,tree)
  +width = Update.extent(T,U.build(T,tree))
  +amount = U.viewed(T,U.build(T,tree),width,index)
  pair = Equal.trans(Array<T> & T,(table,known),Array.get(T,table,index),(table,wanted),
    Equal.sym(Array<T> & T,Array.get(T,table,index),(table,known),exact),seen)
  same = Equal.trans(T,amount,known,wanted,model,
    Equal.cong(Array<T> & T,T,Pair.snd(Array<T>,T),(table,known),(table,wanted),pair))
  rewrite_value(~T,~P,limit,amount,wanted,same,
    model_read(~T,~P,U.build(T,tree),limit,width,Hist.address(width,index),Hist.left_of(width,index),prior))

def replay_read(-T: Data,-table: Array<T>,-copy: Array<T>,+index: U32,+value: T,+same: {copy == table : Array<T>},
  seen: {Array.get(T,table,index) == (table,value) : Array<T> & T}) ->
  {Array.get(T,copy,index) == (copy,value) : Array<T> & T}:
  %Equal.sym(Array<T>,copy,table,same) : {Array.get(T,_,index) == (_,value) : Array<T> & T}
  seen

def read_on_view(~T: Data,~P: @+limit: Nat -> @+value: T -> Data,
  -table: Array<T>,+limit: Nat,+index: U32,+wanted: T,prior: Laws.All(~T,~P,limit,table),
  seen: {Array.get(T,table,index) == (table,wanted) : Array<T> & T},view: U.Snapshot(T,table)) -> P(limit,wanted):
  (+tree,+same) = view
  +width = Update.extent(T,U.build(T,tree))
  read_known(~T,~P,tree,limit,index,wanted,
    rewrite_table(~T,~P,limit,table,U.build(T,tree),Equal.sym(Array<T>,U.build(T,tree),table,same),prior),
    replay_read(T,table,U.build(T,tree),index,wanted,same,seen),
    U.native_read_at_known_size(T,U.build(T,tree),width,index,U.size_matches(T,U.build(T,tree))))

def Laws.codec_array_all_read(T, P, table, limit, index, wanted, prior, seen):
  read_on_view(~T,~P,table,limit,index,wanted,prior,seen,U.snapshot(T,table))

def add_found(~T: Data,~P: @+limit: Nat -> @+value: T -> Data,~add: T -> T -> T,
  +tree: U.Tree<T>,+limit: Nat,closed: Laws.Closed(~T,~P,~add,limit),+index: U32,+amount: T,
  +prior: Laws.All(~T,~P,limit,U.build(T,tree)),valid: P(limit,amount),
  found: U.ReadAt(T,U.build(T,tree),Update.extent(T,U.build(T,tree)),index)) ->
  Laws.All(~T,~P,limit,Sweep.add_mass(~T,~add,index,amount,U.build(T,tree))):
  (+old,(+seen,_)) = found
  -table = U.build(T,tree)
  +value = add(old,amount)
  fresh = closed(old,amount,Laws.codec_array_all_read(~T,~P,U.build(T,tree),limit,index,old,prior,seen),valid)
  -updated = Array.set(T,table,index,value)
  -actual = Sweep.add_mass(~T,~add,index,amount,table)
  change = Equal.cong(Array<T> & T,Array<T>,Sweep.sum_at(~T,~add,index,amount),Array.get(T,table,index),(table,old),seen)
  rewrite_table(~T,~P,limit,updated,actual,Equal.sym(Array<T>,actual,updated,change),
    Laws.codec_array_all_set(~T,~P,U.build(T,tree),limit,index,value,prior,fresh))

def add_snapshot(~T: Data,~P: @+limit: Nat -> @+value: T -> Data,~add: T -> T -> T,
  +limit: Nat,closed: Laws.Closed(~T,~P,~add,limit),+index: U32,+amount: T,-table: Array<T>,prior: Laws.All(~T,~P,limit,table),
  valid: P(limit,amount),view: U.Snapshot(T,table)) ->
  Laws.All(~T,~P,limit,Sweep.add_mass(~T,~add,index,amount,table)):
  (+tree,+same) = view
  -copy = U.build(T,tree)
  +width = Update.extent(T,U.build(T,tree))
  %same : Laws.All(~T,~P,limit,Sweep.add_mass(~T,~add,index,amount,_))
  add_found(~T,~P,~add,tree,limit,closed,index,amount,
    rewrite_table(~T,~P,limit,table,copy,Equal.sym(Array<T>,copy,table,same),prior),valid,
    U.native_read_at_known_size(T,U.build(T,tree),width,index,U.size_matches(T,U.build(T,tree))))

def Laws.codec_array_all_add_mass(T,P,add,limit,closed,index,amount,table,prior,valid):
  add_snapshot(~T,~P,~add,limit,closed,index,amount,table,prior,valid,U.snapshot(T,table))
