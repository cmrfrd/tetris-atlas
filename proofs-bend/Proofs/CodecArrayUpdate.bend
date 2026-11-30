import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecHistogramLaws.bend as Hist
import ./CodecArrayUpdateLaws.bend as Laws
import ./CodecHistogram.bend as Histogram

def edit_changes_selected_value(~T: Data, ~add: T -> T -> T, array: Array<T>, +width: U32, +write: U32, +read: U32, +left_write: Bool, +left_read: Bool, +value: T) ->
  {Laws.value_at(T,Hist.edit_go(~T,~add,array,width,write,value,left_write),width,read,left_read) ==
    Bool.pick(T,Laws.same_leaf(T,array,width,write,read,left_write,left_read),add(Laws.value_at(T,array,width,read,left_read),value),Laws.value_at(T,array,width,read,left_read)) : T}:
  match array left_write left_read:
    case ALeaf{_} _ _: {==}
    case ANode{_,_} True{} False{}: {==}
    case ANode{_,_} False{} True{}: {==}
    case ANode{left,_} True{} True{}:
      +half = U32.shr(width)
      +quarter = U32.shr(half)
      edit_changes_selected_value(~T,~add,left,half,write,read,U32.is_lt(write,quarter),U32.is_lt(read,quarter),value)
    case ANode{_,right} False{} False{}:
      +half = U32.shr(width)
      +quarter = U32.shr(half)
      +x = U32.sub(write,half)
      +y = U32.sub(read,half)
      edit_changes_selected_value(~T,~add,right,half,x,y,U32.is_lt(x,quarter),U32.is_lt(y,quarter),value)

def size_matches(-T: Type, table: Array<T>) ->
  {Array.size(T,table) == (table,Laws.extent(T,table)) : Array<T> & U32}:
  match table:
    case ALeaf{_}: {==}
    case ANode{left,right}:
      Equal.cong(Array<T> & U32,Array<T> & U32,result => Array.size.node(T,right,result),
        Array.size(T,left),(left,Laws.extent(T,left)),size_matches(T,left))

def edit_preserves_width(~T: Data, ~add: T -> T -> T, table: Array<T>, +width: U32, +index: U32, +mass: T, +left: Bool) ->
  {Laws.extent(T,Hist.edit_go(~T,~add,table,width,index,mass,left)) == Laws.extent(T,table) : U32}:
  match table left:
    case ALeaf{_} _: {==}
    case ANode{_,_} False{}: {==}
    case ANode{lo,_} True{}:
      +half = U32.shr(width)
      +side = U32.is_lt(index,U32.shr(half))
      Equal.cong(U32,U32,U32.shl,Laws.extent(T,Hist.edit_go(~T,~add,lo,half,index,mass,side)),Laws.extent(T,lo),
        edit_preserves_width(~T,~add,lo,half,index,mass,side))

def Reading(-T: Data, -table: Array<T>, +width: U32, +index: U32, +side: Bool) -> Type:
  Sigma<&1,&1,T,value =>
    {Array.get.go(T,table,width,index,side) == (table,value) : Array<T> & T} &
    {Laws.value_at(T,table,width,index,side) == value : T}>

def from_left(-T: Data, -left: Array<T>, -right: Array<T>, +width: U32, +index: U32,
  evidence: Reading(T,left,U32.shr(width),index,U32.is_lt(index,U32.shr(U32.shr(width))))) ->
  Reading(T,ANode{left,right},width,index,True{}):
  (+value,(exact,model)) = evidence
  +half = U32.shr(width)
  +side = U32.is_lt(index,U32.shr(half))
  (value,(
    Equal.cong(Array<T> & T,Array<T> & T,read => Array.swap.lo(T,right,read),
      Array.get.go(T,left,half,index,side),(left,value),exact),model))

def from_right(-T: Data, -left: Array<T>, -right: Array<T>, +width: U32, +index: U32,
  evidence: Reading(T,right,U32.shr(width),U32.sub(index,U32.shr(width)),
    U32.is_lt(U32.sub(index,U32.shr(width)),U32.shr(U32.shr(width))))) ->
  Reading(T,ANode{left,right},width,index,False{}):
  (+value,(exact,model)) = evidence
  +half = U32.shr(width)
  +rest = U32.sub(index,half)
  +side = U32.is_lt(rest,U32.shr(half))
  (value,(
    Equal.cong(Array<T> & T,Array<T> & T,read => Array.swap.hi(T,left,read),
      Array.get.go(T,right,half,rest,side),(right,value),exact),model))

def read_go(-T: Data, table: Array<T>, +width: U32, +index: U32, +side: Bool) -> Reading(T,table,width,index,side):
  match table side:
    case ALeaf{value} _: (value,({==},{==}))
    case ANode{left,right} True{}:
      +half = U32.shr(width)
      from_left(T,left,right,width,index,read_go(T,left,half,index,U32.is_lt(index,U32.shr(half))))
    case ANode{left,right} False{}:
      +half = U32.shr(width)
      +rest = U32.sub(index,half)
      from_right(T,left,right,width,index,read_go(T,right,half,rest,U32.is_lt(rest,U32.shr(half))))

def ReadAt(-T: Data,-table: Array<T>,+width: U32,+index: U32) -> Type:
  Sigma<&1,&1,T,value =>
    {Array.get(T,table,index) == (table,value) : Array<T> & T} &
    {Laws.value_at(T,table,width,Hist.address(width,index),Hist.left_of(width,index)) == value : T}>

def read_at_known_size(-T: Data,-table: Array<T>,+width: U32,+index: U32,
  size: {Array.size(T,table) == (table,width) : Array<T> & U32},
  reading: Reading(T,table,width,Hist.address(width,index),Hist.left_of(width,index))) -> ReadAt(T,table,width,index):
  (+value,(read,model)) = reading
  (value,(
    Equal.trans(Array<T> & T,Array.get(T,table,index),
      Array.get.go(T,table,width,Hist.address(width,index),Hist.left_of(width,index)),(table,value),
      Equal.cong(Array<T> & U32,Array<T> & T,args => Array.get.at(T,index,args),Array.size(T,table),(table,width),size),
      read),model))

def native_read_at_known_size(-T: Data, table: Array<T>, +width: U32, +index: U32, size: {Array.size(T,table) == (table,width) : Array<T> & U32}) ->
  ReadAt(T,table,width,index):
  read_at_known_size(T,table,width,index,size,read_go(T,table,width,Hist.address(width,index),Hist.left_of(width,index)))

type Tree<-T: Data> is Data:
  Tip{value: T}
  Fork{left: Tree<T>, right: Tree<T>}

def build(-T: Data, tree: Tree<T>) -> Array<T>:
  match tree:
    case Tip{value}: ALeaf{value}
    case Fork{left,right}: ANode{build(T,left),build(T,right)}

def Snapshot(-T: Data, -table: Array<T>) -> Type:
  Sigma<&1,&1,Tree<T>,tree => {build(T,tree) == table : Array<T>}>

def snapshot_node(-T: Data, -left: Array<T>, -right: Array<T>, lo: Snapshot(T,left), hi: Snapshot(T,right)) ->
  Snapshot(T,ANode{left,right}):
  (+l,l_ok) = lo
  (+r,r_ok) = hi
  (Fork{l,r},Equal.trans(Array<T>,ANode{build(T,l),build(T,r)},ANode{left,build(T,r)},ANode{left,right},
    Equal.cong(Array<T>,Array<T>,a => ANode{a,build(T,r)},build(T,l),left,l_ok),
    Equal.cong(Array<T>,Array<T>,a => ANode{left,a},build(T,r),right,r_ok)))

def snapshot(-T: Data, table: Array<T>) -> Snapshot(T,table):
  match table:
    case ALeaf{value}: (Tip{value},{==})
    case ANode{left,right}: snapshot_node(T,left,right,snapshot(T,left),snapshot(T,right))

def viewed(-T: Data, table: Array<T>, +width: U32, +read: U32) -> T:
  Laws.value_at(T,table,width,Hist.address(width,read),Hist.left_of(width,read))

def updated(~T: Data, ~add: T -> T -> T, table: Array<T>, +width: U32, +write: U32, value: T) -> Array<T>:
  Hist.edit_go(~T,~add,table,width,Hist.address(width,write),value,Hist.left_of(width,write))

def stored_model(~T: Data, ~add: T -> T -> T, -table: Array<T>, -out: Array<T>, -after: Array<T>,
  +width: U32, +write: U32, +value: T, space: {Array.size(T,table) == (table,width) : Array<T> & U32},
  native: {out == after : Array<T>}, model: {Hist.edit(~T,~add,write,value,table) == after : Array<T>}) ->
  {out == updated(~T,~add,table,width,write,value) : Array<T>}:
  +reference = Equal.cong(Array<T> & U32,Array<T>,input => Hist.edit_at(~T,~add,write,value,input),
    Array.size(T,table),(table,width),space)
  Equal.trans(Array<T>,out,after,updated(~T,~add,table,width,write,value),native,
    Equal.trans(Array<T>,after,Hist.edit(~T,~add,write,value,table),updated(~T,~add,table,width,write,value),
      Equal.sym(Array<T>,Hist.edit(~T,~add,write,value,table),after,model),reference))

def stored(~T: Data, -table: Array<T>, +width: U32, +write: U32, +value: T,
  space: {Array.size(T,table) == (table,width) : Array<T> & U32}, proof: Hist.Deposit(~T,~(_ => new => new),table,write,value)) ->
  {Array.set(T,table,write,value) == updated(~T,~(_ => new => new),table,width,write,value) : Array<T>}:
  (after,(old,(read,actual,model))) = proof
  -replace = Sweep.add_mass(~T,~(_ => new => new),write,value,table)
  -write_at = Array.set(T,table,write,value)
  native = Equal.trans(Array<T>,write_at,replace,after,
    Equal.sym(Array<T>,replace,write_at,Equal.cong(Array<T> & T,Array<T>,entry => Sweep.sum_at(~T,~(_ => new => new),write,value,entry),
      Array.get(T,table,write),(table,old),read)),actual)
  stored_model(~T,~(_ => new => new),table,write_at,after,width,write,value,space,native,model)

def deposited(~T: Data, ~add: T -> T -> T, -table: Array<T>, +width: U32, +write: U32, +value: T,
  space: {Array.size(T,table) == (table,width) : Array<T> & U32}, proof: Hist.Deposit(~T,~add,table,write,value)) ->
  {Sweep.add_mass(~T,~add,write,value,table) == updated(~T,~add,table,width,write,value) : Array<T>}:
  (after,(_,(_,native,model))) = proof
  stored_model(~T,~add,table,Sweep.add_mass(~T,~add,write,value,table),after,width,write,value,space,native,model)

def update_width(~T: Data, -before: Array<T>, -after: Array<T>,
  changed: {Laws.extent(T,after) == Laws.extent(T,before) : U32},
  size: {Array.size(T,after) == (after,Laws.extent(T,after)) : Array<T> & U32}) ->
  {Array.size(T,after) == (after,Laws.extent(T,before)) : Array<T> & U32}:
  Equal.trans(Array<T> & U32,Array.size(T,after),(after,Laws.extent(T,after)),(after,Laws.extent(T,before)),size,
    Equal.cong(U32,Array<T> & U32,capacity => (after,capacity),Laws.extent(T,after),Laws.extent(T,before),changed))

def finish(~T: Data, ~add: T -> T -> T, -before: Array<T>, -after: Array<T>, -out: Array<T>, +write: U32, +read: U32, +value: T,
  +written: {out == after : Array<T>},
  prior: ReadAt(T,before,Laws.extent(T,before),read),
  present: ReadAt(T,after,Laws.extent(T,before),read),
  width_ok: {Laws.extent(T,after) == Laws.extent(T,before) : U32},
  changed: {viewed(T,after,Laws.extent(T,before),read) ==
    Bool.pick(T,Laws.matches(T,before,Laws.extent(T,before),write,read),add(viewed(T,before,Laws.extent(T,before),read),value),viewed(T,before,Laws.extent(T,before),read)) : T}) ->
  Laws.Effect(~T,~add,before,out,write,read,value):
  (+old,(read_old,old_model)) = prior
  (+now,(read_new,new_model)) = present
  -width = Laws.extent(T,before)
  -hits = Laws.matches(T,before,width,write,read)
  -model = Bool.pick(T,hits,add(viewed(T,before,width,read),value),viewed(T,before,width,read))
  -expected = Bool.pick(T,hits,add(old,value),old)
  +stored_value = Equal.trans(T,now,viewed(T,after,width,read),expected,
    Equal.sym(T,viewed(T,after,width,read),now,new_model),
    Equal.trans(T,viewed(T,after,width,read),model,expected,changed,
      Equal.cong(T,T,previous => Bool.pick(T,hits,add(previous,value),previous),viewed(T,before,width,read),old,old_model)))
  +used = Equal.cong(Array<T>,Array<T> & T,table => Array.get(T,table,read),out,after,written)
  (old,(read_old,
    Equal.trans(Array<T> & T,Array.get(T,out,read),Array.get(T,after,read),
      (out,expected),used,
      Equal.trans(Array<T> & T,Array.get(T,after,read),(after,now),(out,expected),read_new,
        Equal.trans(Array<T> & T,(after,now),(after,expected),(out,expected),
          Equal.cong(T,Array<T> & T,x => (after,x),now,expected,stored_value),
          Equal.cong(Array<T>,Array<T> & T,table => (table,expected),after,out,
            Equal.sym(Array<T>,out,after,written))))),
    Equal.trans(U32,Laws.extent(T,out),Laws.extent(T,after),Laws.extent(T,before),
      Equal.cong(Array<T>,U32,table => Laws.extent(T,table),out,after,written),width_ok)))

def on_tree(~T: Data, ~add: T -> T -> T, +tree: Tree<T>, +write: U32, +read: U32, +value: T, -out: Array<T>,
  written: {out == updated(~T,~add,build(T,tree),Laws.extent(T,build(T,tree)),write,value) : Array<T>}) ->
  Laws.Effect(~T,~add,build(T,tree),out,write,read,value):
  +width = Laws.extent(T,build(T,tree))
  +write_to = Hist.address(width,write)
  +read_from = Hist.address(width,read)
  +left_write = Hist.left_of(width,write)
  +left_read = Hist.left_of(width,read)
  +initial_size = size_matches(T,build(T,tree))
  +width_ok = edit_preserves_width(~T,~add,build(T,tree),width,write_to,value,left_write)
  +final_size = update_width(T,build(T,tree),updated(~T,~add,build(T,tree),width,write,value),width_ok,
    size_matches(T,updated(~T,~add,build(T,tree),width,write,value)))
  finish(~T,~add,build(T,tree),updated(~T,~add,build(T,tree),width,write,value),out,write,read,value,
    written,
    native_read_at_known_size(T,build(T,tree),width,read,initial_size),
    native_read_at_known_size(T,updated(~T,~add,build(T,tree),width,write,value),width,read,final_size),width_ok,
    edit_changes_selected_value(~T,~add,build(T,tree),width,write_to,read_from,left_write,left_read,value))

def set_snapshot(~T: Data, -array: Array<T>, +write: U32, +read: U32, +value: T, view: Snapshot(T,array)) ->
  Laws.SetEffect(~T,array,write,read,value):
  (+tree,same) = view
  %same : Laws.SetEffect(~T,_,write,read,value)
  +width = Laws.extent(T,build(T,tree))
  on_tree(~T,~(_ => new => new),tree,write,read,value,Array.set(T,build(T,tree),write,value),
    stored(~T,build(T,tree),width,write,value,size_matches(T,build(T,tree)),
      Hist.codec_histogram_deposit_exact(~T,~(_ => new => new),write,value,build(T,tree))))

def deposit_snapshot(~T: Data, ~add: T -> T -> T, -array: Array<T>, +write: U32, +read: U32, +value: T, view: Snapshot(T,array)) ->
  Laws.DepositEffect(~T,~add,array,write,read,value):
  (+tree,same) = view
  %same : Laws.DepositEffect(~T,~add,_,write,read,value)
  +width = Laws.extent(T,build(T,tree))
  on_tree(~T,~add,tree,write,read,value,Sweep.add_mass(~T,~add,write,value,build(T,tree)),
    deposited(~T,~add,build(T,tree),width,write,value,size_matches(T,build(T,tree)),
      Hist.codec_histogram_deposit_exact(~T,~add,write,value,build(T,tree))))

def Laws.codec_array_set_read_exact(T,table,write,read,value):
  set_snapshot(~T,table,write,read,value,snapshot(T,table))

def Laws.codec_array_deposit_read_exact(T,add,table,write,read,value):
  deposit_snapshot(~T,~add,table,write,read,value,snapshot(T,table))
