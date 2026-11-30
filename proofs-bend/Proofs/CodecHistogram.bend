import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecHistogramLaws.bend as Laws

def LeafUpdate(~T: Data, ~add: T -> T -> T, -a: Array<T>, +width: U32, +index: U32,
  +mass: T, +side: Bool) -> Type:
  Sigma<&1,&1,Array<T>,edited => Sigma<&1,&1,T,value =>
    {Array.get.go(T,a,width,index,side) == (a,value) : Array<T> & T} &
    {Array.swap.go(T,a,width,index,add(value,mass),side) ==
      (edited,value) : Array<T> & T} &
    {Laws.edit_go(~T,~add,a,width,index,mass,side) == edited : Array<T>}>>

def edit_left(~T: Data, ~add: T -> T -> T, -left: Array<T>, right: Array<T>,
  +width: U32, +index: U32, +mass: T,
  done: LeafUpdate(~T,~add,left,U32.shr(width),index,mass,U32.is_lt(index,U32.shr(U32.shr(width))))) ->
  LeafUpdate(~T,~add,ANode{left,right},width,index,mass,True{}):
  (edited,(+old,(get,swap,model))) = done
  +half = U32.shr(width)
  +side = U32.is_lt(index,U32.shr(half))
  (ANode{edited,right},(old,(
    Equal.cong(Array<T> & T,Array<T> & T,r => Array.swap.lo(T,right,r),
      Array.get.go(T,left,half,index,side),(left,old),get),
    Equal.cong(Array<T> & T,Array<T> & T,r => Array.swap.lo(T,right,r),
      Array.swap.go(T,left,half,index,add(old,mass),side),
      (edited,old),swap),
    Equal.cong(Array<T>,Array<T>,a => ANode{a,right},Laws.edit_go(~T,~add,left,half,index,mass,side),edited,model))))

def edit_right(~T: Data, ~add: T -> T -> T, left: Array<T>, -right: Array<T>,
  +width: U32, +index: U32, +mass: T,
  done: LeafUpdate(~T,~add,right,U32.shr(width),U32.sub(index,U32.shr(width)),mass,
    U32.is_lt(U32.sub(index,U32.shr(width)),U32.shr(U32.shr(width))))) ->
  LeafUpdate(~T,~add,ANode{left,right},width,index,mass,False{}):
  (edited,(+old,(get,swap,model))) = done
  +half = U32.shr(width)
  +next = U32.sub(index,half)
  +side = U32.is_lt(next,U32.shr(half))
  (ANode{left,edited},(old,(
    Equal.cong(Array<T> & T,Array<T> & T,r => Array.swap.hi(T,left,r),
      Array.get.go(T,right,half,next,side),(right,old),get),
    Equal.cong(Array<T> & T,Array<T> & T,r => Array.swap.hi(T,left,r),
      Array.swap.go(T,right,half,next,add(old,mass),side),
      (edited,old),swap),
    Equal.cong(Array<T>,Array<T>,a => ANode{left,a},Laws.edit_go(~T,~add,right,half,next,mass,side),edited,model))))

def update_leaf(~T: Data, ~add: T -> T -> T, a: Array<T>, +width: U32, +index: U32,
  +mass: T, +side: Bool) -> LeafUpdate(~T,~add,a,width,index,mass,side):
  match a side:
    case ALeaf{+value} _: (ALeaf{add(value,mass)},(value,({==},{==},{==})))
    case ANode{left,right} True{}:
      +half = U32.shr(width)
      +side = U32.is_lt(index,U32.shr(half))
      edit_left(~T,~add,left,right,width,index,mass,update_leaf(~T,~add,left,half,index,mass,side))
    case ANode{left,right} False{}:
      +half = U32.shr(width)
      +next = U32.sub(index,half)
      +side = U32.is_lt(next,U32.shr(half))
      edit_right(~T,~add,left,right,width,index,mass,update_leaf(~T,~add,right,half,next,mass,side))

def SizedArray(-T: Data, -a: Array<T>) -> Type:
  Sigma<&1,&1,Array<T>, fresh => Sigma<&1,&1,U32, width =>
    {Array.size(T,a) == (fresh,width) : Array<T> & U32} & {fresh == a : Array<T>}>>

def size_left(-T: Data, -left: Array<T>, right: Array<T>, proof: SizedArray(T,left)) -> SizedArray(T,ANode{left,right}):
  (fresh,(+width,(size,same))) = proof
  (ANode{fresh,right},(U32.shl(width),(
    Equal.cong(Array<T> & U32,Array<T> & U32,r => Array.size.node(T,right,r),Array.size(T,left),(fresh,width),size),
    Equal.cong(Array<T>,Array<T>,x => ANode{x,right},fresh,left,same))))

def size_preserved(-T: Data, a: Array<T>) -> SizedArray(T,a):
  match a:
    case ALeaf{value}: (ALeaf{value},(1,({==},{==})))
    case ANode{left,right}: size_left(T,left,right,size_preserved(T,left))

def finish(~T: Data, ~add: T -> T -> T, -array: Array<T>, -fresh: Array<T>, +index: U32, +mass: T, +width: U32,
  +split: {Array.size(T,array) == (fresh,width) : Array<T> & U32},
  +same: {fresh == array : Array<T>},
  proof: LeafUpdate(~T,~add,fresh,width,Laws.address(width,index),mass,Laws.left_of(width,index))) ->
  Laws.Deposit(~T,~add,array,index,mass):
  (edited,(+old,(get,swap,model))) = proof
  +j = Laws.address(width,index)
  +side = Laws.left_of(width,index)
  +updated = add(old,mass)
  +sized_fresh = Equal.trans(Array<T> & U32,Array.size(T,fresh),Array.size(T,array),(fresh,width),
    Equal.cong(Array<T>,Array<T> & U32,tree => Array.size(T,tree),fresh,array,same),split)
  +get_at = Equal.trans(Array<T> & T,Array.get(T,array,index),Array.get.go(T,fresh,width,j,side),(fresh,old),
    Equal.cong(Array<T> & U32,Array<T> & T,args => Array.get.at(T,index,args),Array.size(T,array),(fresh,width),split),get)
  +put = Equal.trans(Array<T> & T,Array.swap(T,fresh,index,updated),Array.swap.go(T,fresh,width,j,updated,side),
    (edited,old),Equal.cong(Array<T> & U32,Array<T> & T,args => Array.swap.at(T,index,updated,args),
      Array.size(T,fresh),(fresh,width),sized_fresh),swap)
  (edited,(old,(
    Equal.trans(Array<T> & T,Array.get(T,array,index),(fresh,old),(array,old),get_at,
      Equal.cong(Array<T>,Array<T> & T,tree => (tree,old),fresh,array,same)),
    Equal.trans(Array<T>,Sweep.add_mass(~T,~add,index,mass,array),Array.set(T,fresh,index,updated),edited,
      Equal.cong(Array<T> & T,Array<T>,entry => Sweep.sum_at(~T,~add,index,mass,entry),Array.get(T,array,index),(fresh,old),get_at),
      Equal.cong(Array<T> & T,Array<T>,args => Array.set.fin(T,args),Array.swap(T,fresh,index,updated),(edited,old),put)),
    Equal.trans(Array<T>,Laws.edit(~T,~add,index,mass,array),Laws.edit_go(~T,~add,fresh,width,j,mass,side),edited,
      Equal.cong(Array<T> & U32,Array<T>,args => Laws.edit_at(~T,~add,index,mass,args),
        Array.size(T,array),(fresh,width),split),model))))

def after_size(~T: Data, ~add: T -> T -> T, -array: Array<T>, +index: U32, +mass: T, proof: SizedArray(T,array)) ->
  Laws.Deposit(~T,~add,array,index,mass):
  (fresh,(+width,(split,same))) = proof
  finish(~T,~add,array,fresh,index,mass,width,split,same,
    update_leaf(~T,~add,fresh,width,Laws.address(width,index),mass,Laws.left_of(width,index)))

def Laws.codec_histogram_deposit_exact(T,add,index,mass,array):
  after_size(~T,~add,array,index,mass,size_preserved(T,array))

def uniform_read_go(-T: Data, +depth: Nat, +value: T, +width: U32, +index: U32, +left: Bool) ->
  {Array.get.go(T,Array.new(T,depth,value),width,index,left) == (Array.new(T,depth,value),value) : Array<T> & T}:
  match depth left:
    case 0n _: {==}
    case 1n++k True{}:
      +half = U32.shr(width)
      +side = U32.is_lt(index,U32.shr(half))
      Equal.cong(Array<T> & T,Array<T> & T,read => Array.swap.lo(T,Array.new(T,k,value),read),
        Array.get.go(T,Array.new(T,k,value),half,index,side),(Array.new(T,k,value),value),
        uniform_read_go(T,k,value,half,index,side))
    case 1n++k False{}:
      +half = U32.shr(width)
      +next = U32.sub(index,half)
      +side = U32.is_lt(next,U32.shr(half))
      Equal.cong(Array<T> & T,Array<T> & T,read => Array.swap.hi(T,Array.new(T,k,value),read),
        Array.get.go(T,Array.new(T,k,value),half,next,side),(Array.new(T,k,value),value),
        uniform_read_go(T,k,value,half,next,side))

def read_uniform_sized(-T: Data, +depth: Nat, +value: T, +index: U32, size: SizedArray(T,Array.new(T,depth,value))) ->
  {Array.get(T,Array.new(T,depth,value),index) == (Array.new(T,depth,value),value) : Array<T> & T}:
  (fresh,(+width,(sized,same))) = size
  +address = Laws.address(width,index)
  +left = Laws.left_of(width,index)
  +original = Equal.trans(Array<T> & U32,Array.size(T,Array.new(T,depth,value)),(fresh,width),(Array.new(T,depth,value),width),
    sized,Equal.cong(Array<T>,Array<T> & U32,a => (a,width),fresh,Array.new(T,depth,value),same))
  Equal.trans(Array<T> & T,Array.get(T,Array.new(T,depth,value),index),
    Array.get.go(T,Array.new(T,depth,value),width,address,left),(Array.new(T,depth,value),value),
    Equal.cong(Array<T> & U32,Array<T> & T,args => Array.get.at(T,index,args),
      Array.size(T,Array.new(T,depth,value)),(Array.new(T,depth,value),width),original),
    uniform_read_go(T,depth,value,width,address,left))

def Laws.codec_histogram_uniform_read(T,depth,value,index):
  read_uniform_sized(T,depth,value,index,size_preserved(T,Array.new(T,depth,value)))
