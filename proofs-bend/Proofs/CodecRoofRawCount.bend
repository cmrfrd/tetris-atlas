import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as A
import ./CodecArrayAddressLaws.bend as Address
import ./CodecArrayUpdate.bend as U
import ./CodecHistogramMasked.bend as MaskProof
import ./CodecHistogramMaskedLaws.bend as Mask
import ./CodecHistogramLaws.bend as Hist
import ./CodecRoofRawCountLaws.bend as Laws

def adjust(+query: Laws.Query,+prior: Nat,+next: Nat,-table: Array<Nat>,
  same: {prior == next : Nat},known: Laws.Ready(query,prior,table)) -> Laws.Ready(query,next,table):
  %same : Laws.Ready(query,_,table)
  known

def add_zero(+query: Laws.Query,+initial: Nat,-table: Array<Nat>,known: Laws.Ready(query,initial,table)) ->
  Laws.Ready(query,Nat.add(initial,0n),table):
  adjust(query,initial,Nat.add(initial,0n),table,
    Equal.sym(Nat,Nat.add(initial,0n),initial,A.add_zero(initial)),known)

def increment(saved: Nat, _: Nat) -> Nat:
  1n+saved

def update_equiv(+write: U32,entry: Array<Nat> & Nat) ->
  {Sweep.sum_at(~Nat,~increment,write,1n,entry) == Upper.revise(write,entry) : Array<Nat>}:
  (_,_) = entry
  {==}

def deposited(+write: U32,table: Array<Nat>) ->
  {Sweep.add_mass(~Nat,~increment,write,1n,table) == Upper.add_if(True{},write,table) : Array<Nat>}:
  update_equiv(write,Array.get(Nat,table,write))

def read_transfer(+hit: Bool,+old: Nat) ->
  {Bool.pick(Nat,hit,1n+old,old) == Nat.add(old,Bool.pick(Nat,hit,1n,0n)) : Nat}:
  match hit:
    case True{}: A.add_comm(1n,old)
    case False{}: Equal.sym(Nat,Nat.add(old,0n),old,A.add_zero(old))

def seen_count(+read: U32,-table: Array<Nat>,+n: Nat,observed: {Array.get(Nat,table,read) == (table,n) : Array<Nat> & Nat}) ->
  {Laws.read_count(read,table) == n : Nat}:
  Equal.cong(Array<Nat> & Nat,Nat,Laws.amount,Array.get(Nat,table,read),(table,n),observed)

def read_deposit(+depth: Nat,+write: U32,+read: U32,+initial: Nat,-table: Array<Nat>,-after: Array<Nat>,
  known: {Laws.read_count(read,table) == initial : Nat},receipt: Mask.MaskedEffect(~Nat,~increment,depth,table,after,write,read,1n)) ->
  {Laws.read_count(read,after) == Nat.add(initial,Laws.leaf_amount(True{},depth,write,read)) : Nat}:
  (+old,(prior,edited)) = receipt
  +hit = Mask.same_address(depth,write,read)
  +delta = Laws.leaf_amount(True{},depth,write,read)
  +value = Bool.pick(Nat,hit,1n+old,old)
  +existing = Equal.trans(Nat,old,Laws.read_count(read,table),initial,
    Equal.sym(Nat,Laws.read_count(read,table),old,seen_count(read,table,old,prior)),known)
  Equal.trans(Nat,Laws.read_count(read,after),value,Nat.add(initial,delta),seen_count(read,after,value,edited),
    Equal.trans(Nat,value,Nat.add(old,delta),Nat.add(initial,delta),read_transfer(hit,old),
      Equal.cong(Nat,Nat,n => Nat.add(n,delta),old,initial,existing)))

def place_from_tree(+depth: Nat,+write: U32,+read: U32,+cap: Nat,+border: Frontier.Border,+initial: Nat,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+tree: U.Tree<Nat>,
  known: Laws.Ready(Laws.Query{depth,read,cap,border},initial,U.build(Nat,tree))) ->
  Laws.Ready(Laws.Query{depth,read,cap,border},Nat.add(initial,Laws.leaf_amount(True{},depth,write,read)),
    Upper.add_if(True{},write,U.build(Nat,tree))):
  (+shape,value) = known
  -table = U.build(Nat,tree)
  -after = Sweep.add_mass(~Nat,~increment,write,1n,table)
  %deposited(write,U.build(Nat,tree)) :
    Laws.Ready(Laws.Query{depth,read,cap,border},Nat.add(initial,Laws.leaf_amount(True{},depth,write,read)),_)
  (Address.codec_array_deposit_preserves_depth(~Nat,~increment,depth,U.build(Nat,tree),write,1n,shape),
    read_deposit(depth,write,read,initial,table,after,value,
      Mask.codec_histogram_deposit_at_masked_address(~Nat,~increment,U.build(Nat,tree),depth,write,read,1n,scope,shape)))

def query_read(query: Laws.Query) -> U32:
  Laws.Query{_,read,_,_} = query
  read

def rebase(+query: Laws.Query,+initial: Nat,-table: Array<Nat>,-other: Array<Nat>,
  same: {other == table : Array<Nat>},known: Laws.Ready(query,initial,table)) -> Laws.Ready(query,initial,other):
  %Equal.sym(Array<Nat>,other,table,same) : Laws.Ready(query,initial,_)
  known

def leaf_at(+query: Laws.Query,accept: Bool,+write: U32,+initial: Nat,-table: Array<Nat>,
  +scope: {Nat.is_le(Laws.depth(query),31n) == True{} : Bool},known: Laws.Ready(query,initial,table),
  view: U.Snapshot(Nat,table)) ->
  Laws.Ready(query,Nat.add(initial,Laws.leaf_amount(accept,Laws.depth(query),write,query_read(query))),Upper.add_if(accept,write,table)):
  match query accept:
    case _ False{}: add_zero(query,initial,table,known)
    case Laws.Query{depth,read,cap,border} True{}:
      (+tree,+same) = view
      %same : Laws.Ready(query,Nat.add(initial,Laws.leaf_amount(True{},depth,write,read)),Upper.add_if(True{},write,_))
      place_from_tree(depth,write,read,cap,border,initial,scope,tree,
        rebase(query,initial,table,U.build(Nat,tree),same,known))

def leaf_exact(+query: Laws.Query,+options: +List<Upper.Byte>,+cursor: Upper.Cursor,+initial: Nat,table: Array<Nat>,
  scope: {Nat.is_le(Laws.depth(query),31n) == True{} : Bool},known: Laws.Ready(query,initial,table)) ->
  Laws.Ready(query,Nat.add(initial,Laws.leaf(query,cursor)),Laws.run(query,[],options,cursor,table)):
  Laws.Query{depth,_,cap,border} = query
  leaf_at(query,Upper.terminal(cursor,cap,border),Upper.bucket_of(cursor),initial,table,scope,known,U.snapshot(Nat,table))

def then(+query: Laws.Query,+initial: Nat,+head: Nat,+tail: Nat,-table: Array<Nat>,
  step: Array<Nat> -> Array<Nat>,-rest: Array<Nat> -> Array<Nat>,
  known: Laws.Ready(query,initial,table),view: U.Snapshot(Nat,table),
  first: @start: Array<Nat> -> Laws.Ready(query,initial,start) -> Laws.Ready(query,Nat.add(initial,head),step(start)),
  later: @next: Array<Nat> -> Laws.Ready(query,Nat.add(initial,head),next) ->
    Laws.Ready(query,Nat.add(Nat.add(initial,head),tail),rest(next))) ->
  Laws.Ready(query,Nat.add(initial,Nat.add(head,tail)),rest(step(table))):
  (+tree,+same) = view
  %same : Laws.Ready(query,Nat.add(initial,Nat.add(head,tail)),rest(step(_)))
  adjust(query,Nat.add(Nat.add(initial,head),tail),Nat.add(initial,Nat.add(head,tail)),rest(step(U.build(Nat,tree))),A.add_assoc(initial,head,tail),
    later(step(U.build(Nat,tree)),first(U.build(Nat,tree),rebase(query,initial,table,U.build(Nat,tree),same,known))))

def conditional(+query: Laws.Query,+initial: Nat,+added: Nat,blocked: Bool,table: Array<Nat>,descend: Array<Nat> -> Array<Nat>,
  known: Laws.Ready(query,initial,table),
  checked: @start: Array<Nat> -> Laws.Ready(query,initial,start) -> Laws.Ready(query,Nat.add(initial,added),descend(start))) ->
  Laws.Ready(query,Nat.add(initial,Laws.branch(blocked,_ => added)),Upper.continue_if(blocked,table,descend)):
  match blocked:
    case True{}: add_zero(query,initial,table,known)
    case False{}: checked(table,known)

def Laws.codec_roof_raw_word_count_exact(schedule,options,cursor,query,initial,table,scope,known):
  match schedule options query:
    case Nil{} _ _: leaf_exact(query,options,cursor,initial,table,scope,known)
    case Con{_,_} Nil{} Laws.Query{_,_,_,_}: add_zero(query,initial,table,known)
    case Con{Upper.Stage{+all,+shapes},+suffix} Con{+head,+tail} Laws.Query{+depth,+read,+cap,+border}:
      +blocked = Frontier.possible(Upper.window(cursor,head),shapes)
      +child = Upper.join(cursor,head)
      +next_options = Upper.head_options(suffix)
      +subcount = Laws.recurrence(suffix,next_options,child,query)
      +right = Laws.recurrence(schedule,tail,cursor,query)
      +left = Laws.branch(blocked,_ => subcount)
      then(query,initial,left,right,table,
        begin => Upper.continue_if(blocked,begin,stage => Laws.run(query,suffix,next_options,child,stage)),
        next => Laws.run(query,schedule,tail,cursor,next),known,U.snapshot(Nat,table),
        begin => ready => conditional(query,initial,subcount,blocked,begin,stage => Laws.run(query,suffix,next_options,child,stage),ready,
          stage => checked => Laws.codec_roof_raw_word_count_exact(suffix,next_options,child,query,initial,stage,scope,checked)),
        next => ready => Laws.codec_roof_raw_word_count_exact(schedule,tail,cursor,query,Nat.add(initial,left),next,scope,ready))

def Laws.codec_roof_raw_histogram_exact(schedule,query,scope):
  Laws.Query{depth,read,_,_} = query
  Laws.codec_roof_raw_word_count_exact(schedule,Upper.head_options(schedule),Upper.initial(),query,0n,
    Array.new(Nat,depth,0n),scope,
    (Address.codec_array_allocate_depth(Nat,depth,0n),
      seen_count(read,Array.new(Nat,depth,0n),0n,Hist.codec_histogram_uniform_read(Nat,depth,0n,read))))
