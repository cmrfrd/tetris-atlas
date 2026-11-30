import Base
import ./Arithmetic.bend as A
import ./CodecArrayUpdate.bend as U
import ./CodecArrayUpdateLaws.bend as Update
import ./CodecHistogram.bend as Native
import ./CodecHistogramLaws.bend as Hist
import ./CodecRoofSpanWrite.bend as Write
import ./CodecArrayMassLaws.bend as Laws

def move_delta(+old: Nat,+other: Nat,+delta: Nat) ->
  {Nat.add(Nat.add(old,delta),other) == Nat.add(Nat.add(old,other),delta) : Nat}:
  Equal.trans(Nat,Nat.add(Nat.add(old,delta),other),Nat.add(old,Nat.add(delta,other)),Nat.add(Nat.add(old,other),delta),
    A.add_assoc(old,delta,other),
    Equal.trans(Nat,Nat.add(old,Nat.add(delta,other)),Nat.add(old,Nat.add(other,delta)),Nat.add(Nat.add(old,other),delta),
      Equal.cong(Nat,Nat,rest => Nat.add(old,rest),Nat.add(delta,other),Nat.add(other,delta),A.add_comm(delta,other)),
      Equal.sym(Nat,Nat.add(Nat.add(old,other),delta),Nat.add(old,Nat.add(other,delta)),A.add_assoc(old,other,delta))))

def model_delta(~T: Data,~mass: T -> Nat,+tree: U.Tree<T>,+width: U32,+index: U32,side: Bool,+new: T,+delta: Nat,
  scalar: {mass(new) == Nat.add(mass(Update.value_at(T,U.build(T,tree),width,index,side)),delta) : Nat}) ->
  {Laws.total(~T,~mass,Hist.edit_go(~T,~(_ => item => item),U.build(T,tree),width,index,new,side)) == Nat.add(Laws.total(~T,~mass,U.build(T,tree)),delta) : Nat}:
  match tree side:
    case U.Tip{_} _: scalar
    case U.Fork{+left,+right} True{}:
      +half = U32.shr(width)
      +choose = U32.is_lt(index,U32.shr(half))
      +before = Laws.total(~T,~mass,U.build(T,left))
      +other = Laws.total(~T,~mass,U.build(T,right))
      +after = Laws.total(~T,~mass,Hist.edit_go(~T,~(_ => item => item),U.build(T,left),half,index,new,choose))
      Equal.trans(Nat,Nat.add(after,other),Nat.add(Nat.add(before,delta),other),Nat.add(Nat.add(before,other),delta),
        Equal.cong(Nat,Nat,n => Nat.add(n,other),after,Nat.add(before,delta),model_delta(~T,~mass,left,half,index,choose,new,delta,scalar)),
        move_delta(before,other,delta))
    case U.Fork{+left,+right} False{}:
      +half = U32.shr(width)
      +rest = U32.sub(index,half)
      +choose = U32.is_lt(rest,U32.shr(half))
      +before = Laws.total(~T,~mass,U.build(T,right))
      +other = Laws.total(~T,~mass,U.build(T,left))
      +after = Laws.total(~T,~mass,Hist.edit_go(~T,~(_ => item => item),U.build(T,right),half,rest,new,choose))
      Equal.trans(Nat,Nat.add(other,after),Nat.add(other,Nat.add(before,delta)),Nat.add(Nat.add(other,before),delta),
        Equal.cong(Nat,Nat,n => Nat.add(other,n),after,Nat.add(before,delta),model_delta(~T,~mass,right,half,rest,choose,new,delta,scalar)),
        Equal.sym(Nat,Nat.add(Nat.add(other,before),delta),Nat.add(other,Nat.add(before,delta)),A.add_assoc(other,before,delta)))

def on_tree(~T: Data,~mass: T -> Nat,
  +tree: U.Tree<T>,+index: U32,+new: T,+prior: T,+delta: Nat,
  seen: {Array.get(T,U.build(T,tree),index) == (U.build(T,tree),prior) : Array<T> & T},
  scalar: {mass(new) == Nat.add(mass(prior),delta) : Nat},
  proof: U.ReadAt(T,U.build(T,tree),Update.extent(T,U.build(T,tree)),index)) ->
  {Laws.total(~T,~mass,Array.set(T,U.build(T,tree),index,new)) == Nat.add(Laws.total(~T,~mass,U.build(T,tree)),delta) : Nat}:
  (+observed,(exact,model)) = proof
  +width = Update.extent(T,U.build(T,tree))
  +address = Hist.address(width,index)
  +side = Hist.left_of(width,index)
  +derived = U.viewed(T,U.build(T,tree),width,index)
  -after = Array.set(T,U.build(T,tree),index,new)
  -before = Hist.edit_go(~T,~(_ => item => item),U.build(T,tree),width,address,new,side)
  scalar_exact = Equal.trans(T,derived,observed,prior,model,Write.read_value(T,U.build(T,tree),index,observed,prior,exact,seen))
  paired = Equal.trans(Nat,mass(new),Nat.add(mass(prior),delta),Nat.add(mass(derived),delta),scalar,
    Equal.cong(T,Nat,item => Nat.add(mass(item),delta),prior,derived,Equal.sym(T,derived,prior,scalar_exact)))
  native = U.stored(~T,U.build(T,tree),width,index,new,U.size_matches(T,U.build(T,tree)),
    Hist.codec_histogram_deposit_exact(~T,~(_ => item => item),index,new,U.build(T,tree)))
  Equal.trans(Nat,Laws.total(~T,~mass,after),Laws.total(~T,~mass,before),Nat.add(Laws.total(~T,~mass,U.build(T,tree)),delta),
    Equal.cong(Array<T>,Nat,table => Laws.total(~T,~mass,table),after,before,native),model_delta(~T,~mass,tree,width,address,side,new,delta,paired))

def native_delta(~T: Data,~mass: T -> Nat,-table: Array<T>,+index: U32,+new: T,+prior: T,+delta: Nat,
  seen: {Array.get(T,table,index) == (table,prior) : Array<T> & T},scalar: {mass(new) == Nat.add(mass(prior),delta) : Nat},
  view: U.Snapshot(T,table)) ->
  {Laws.total(~T,~mass,Array.set(T,table,index,new)) == Nat.add(Laws.total(~T,~mass,table),delta) : Nat}:
  (+tree,+same) = view
  %same : {Laws.total(~T,~mass,Array.set(T,_,index,new)) == Nat.add(Laws.total(~T,~mass,_),delta) : Nat}
  +width = Update.extent(T,U.build(T,tree))
  verified = Equal.trans(Array<T> & T,Array.get(T,U.build(T,tree),index),Array.get(T,table,index),(U.build(T,tree),prior),
    Equal.cong(Array<T>,Array<T> & T,array => Array.get(T,array,index),U.build(T,tree),table,same),
    Equal.trans(Array<T> & T,Array.get(T,table,index),(table,prior),(U.build(T,tree),prior),seen,
      Equal.cong(Array<T>,Array<T> & T,array => (array,prior),table,U.build(T,tree),Equal.sym(Array<T>,U.build(T,tree),table,same))))
  on_tree(~T,~mass,tree,index,new,prior,delta,verified,scalar,
    U.native_read_at_known_size(T,U.build(T,tree),width,index,U.size_matches(T,U.build(T,tree))))

def Laws.codec_array_set_adds_mass(T,mass,table,index,new,prior,delta,seen,scalar):
  native_delta(~T,~mass,table,index,new,prior,delta,seen,scalar,U.snapshot(T,table))

def Laws.codec_array_total_agrees(T,left,right,agree,table):
  match table:
    case ALeaf{value}: agree(value)
    case ANode{lo,hi}:
      -a = Laws.total(~T,~left,lo)
      -b = Laws.total(~T,~left,hi)
      -c = Laws.total(~T,~right,lo)
      -d = Laws.total(~T,~right,hi)
      Equal.trans(Nat,Nat.add(a,b),Nat.add(c,b),Nat.add(c,d),
        Equal.cong(Nat,Nat,n => Nat.add(n,b),a,c,Laws.codec_array_total_agrees(~T,~left,~right,~agree,lo)),
        Equal.cong(Nat,Nat,n => Nat.add(c,n),b,d,Laws.codec_array_total_agrees(~T,~left,~right,~agree,hi)))
