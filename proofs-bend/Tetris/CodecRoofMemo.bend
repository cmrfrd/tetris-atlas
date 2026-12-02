# Cache successful split receipts on caller-supplied paths. Cold subtrees use
# the ordinary walker. A warm operation adds at most one node per supplied bit.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecRoofBound.bend as Bound
import ./CodecRoofDense.bend as Dense
import ./CodecRowSweep.bend as Sweep
import ./CodecRowSweepWide.bend as Wide

type Tree is Data:
  Cold{}
  Warm{fork: Dense.Fork, zero: Tree, one: Tree}

type Plan<-n: Nat> is Data:
  Plan{dense: Dense.Plan<n>, tree: Tree}

def open(-n: Nat, plan: Dense.Plan<n>) -> Plan<n>:
  Plan{plan,Cold{}}

def child(+n: Nat, state: Sweep.Cursor, reversed: +List<Bool>, +bit: Bool, mass: Dense.Mass) -> Dense.Cursor:
  Dense.Cursor{Sweep.step(n,state,bit),Con{bit,reversed},mass}

def next(+n: Nat, +state: Sweep.Cursor, +reversed: +List<Bool>, bit: Bool, fork: Dense.Fork) -> Dense.Cursor:
  match bit fork:
    case False{} Dense.Fork{zero,_}: child(n,state,reversed,False{},zero)
    case True{} Dense.Fork{_,one}: child(n,state,reversed,True{},one)

def visit(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  base: Nat,n: Nat,key: Catalog.Key,fuel: Nat,zero: Sweep.Cursor,reversed: +List<Bool>,whole: Dense.Mass,tree: Tree,
  use: @+fork: Dense.Fork -> @+left: Tree -> @+right: Tree -> Dense.Outcome<Tree>) -> Dense.Outcome<Tree>:
  match tree:
    case Cold{}:
      Dense.bind(Dense.Fork,Tree,Dense.children_at(~count,~weight,base,n,key,fuel,zero,reversed,whole),
        +fork => use(fork,Cold{},Cold{}))
    case Warm{fork,left,right}: use(fork,left,right)

def install(bit: Bool,+fork: Dense.Fork,+left: Tree,+right: Tree,
  descend: Tree -> Dense.Outcome<Tree>) -> Dense.Outcome<Tree>:
  match bit:
    case False{}: Dense.bind(Tree,Tree,descend(left),child => Dense.Found{Warm{fork,child,right}})
    case True{}: Dense.bind(Tree,Tree,descend(right),child => Dense.Found{Warm{fork,left,child}})

def warm_at(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+steps: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,cursor: Dense.Cursor,prefix: Word(steps),tree: Tree) -> Dense.Outcome<Tree>:
  match steps cursor prefix:
    case 0n _ WNil{}: Dense.Found{tree}
    case _ Dense.Cursor{_,_,Dense.Mass{_,Digits.NumberZero{}}} _: Dense.Found{tree}
    case 1n++p Dense.Cursor{+state,+reversed,whole} WCon{+bit,rest}:
      +left = Nat.add(p,n)
      visit(~count,~weight,base,left,key,fuel,Sweep.step(left,state,False{}),reversed,whole,tree,
        +fork => zero => one => install(bit,fork,zero,one,old =>
          warm_at(~count,~weight,base,p,n,key,fuel,next(left,state,reversed,bit,fork),rest,old)))

def warm_with_at(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  base: Nat,+p: Nat,+n: Nat,prefix: Word(p),plan: Plan<Nat.add(p,n)>) -> Dense.Outcome<Plan<Nat.add(p,n)>>:
  Plan{Dense.Plan{+key,+fuel,+root},tree} = plan
  Dense.bind(Tree,Plan<Nat.add(p,n)>,warm_at(~count,~weight,base,p,n,key,fuel,root,prefix,tree),
    new => Dense.Found{Plan{Dense.Plan{key,fuel,root},new}})

def warm(p: Nat,n: Nat,prefix: Word(p),plan: Plan<Nat.add(p,n)>) -> Dense.Outcome<Plan<Nat.add(p,n)>>:
  warm_with_at(~Bound.exact_charged,~Wide.mass,Digits.radix(),p,n,prefix,plan)

def rank_at(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  tree: Tree,+base: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,cursor: Dense.Cursor,word: Word(n),
  offset: Digits.Number) -> Dense.Outcome<Digits.Number>:
  match tree:
    case Cold{}: Dense.rank_at(~count,~weight,base,n,key,fuel,cursor,word,offset)
    case Warm{fork,zero,one}:
      match n cursor word:
        case 0n _ _: Dense.rank_at(~count,~weight,base,0n,key,fuel,cursor,word,offset)
        case m Dense.Cursor{_,_,Dense.Mass{_,Digits.NumberZero{}}} _: Dense.rank_at(~count,~weight,base,m,key,fuel,cursor,word,offset)
        case 1n++k Dense.Cursor{state,reversed,_} WCon{False{},tail}:
          Dense.rank_fork(base,k,state,reversed,False{},fork,offset,
            next => amount => rank_at(~count,~weight,zero,base,k,key,fuel,next,tail,amount))
        case 1n++k Dense.Cursor{state,reversed,_} WCon{True{},tail}:
          Dense.rank_fork(base,k,state,reversed,True{},fork,offset,
            next => amount => rank_at(~count,~weight,one,base,k,key,fuel,next,tail,amount))

def select_at(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  tree: Tree,+base: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,cursor: Dense.Cursor,id: Digits.Number) -> Dense.Outcome<Word(n)>:
  match tree:
    case Cold{}: Dense.select_at(~count,~weight,base,n,key,fuel,cursor,id)
    case Warm{fork,zero,one}:
      match n cursor:
        case 0n _: Dense.select_at(~count,~weight,base,0n,key,fuel,cursor,id)
        case m Dense.Cursor{_,_,Dense.Mass{_,Digits.NumberZero{}}}: Dense.select_at(~count,~weight,base,m,key,fuel,cursor,id)
        case 1n++k Dense.Cursor{+state,+reversed,_}:
          Dense.select_fork(k,base,id,fork,
            parts => index => select_at(~count,~weight,zero,base,k,key,fuel,child(k,state,reversed,False{},parts),index),
            parts => index => select_at(~count,~weight,one,base,k,key,fuel,child(k,state,reversed,True{},parts),index))

def encode_with_at(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  base: Nat,n: Nat,plan: Plan<n>,word: Word(n)) -> Dense.Outcome<Digits.Number>:
  Plan{Dense.Plan{key,fuel,root},tree} = plan
  rank_at(~count,~weight,tree,base,n,key,fuel,root,word,Digits.NumberZero{})

def decode_if(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  base: Nat,n: Nat,plan: Plan<n>,id: Digits.Number,allowed: Bool) -> Dense.Outcome<Word(n)>:
  match plan allowed:
    case _ False{}: Dense.Missing{}
    case Plan{Dense.Plan{key,fuel,root},tree} True{}: select_at(~count,~weight,tree,base,n,key,fuel,root,id)

def decode_with_at(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+n: Nat,+plan: Plan<n>,+id: Digits.Number) -> Dense.Outcome<Word(n)>:
  Plan{dense,_} = plan
  decode_if(~count,~weight,base,n,plan,id,Digits.contains_at(base,id,Dense.capacity_at(base,n,dense)))

def encode(n: Nat,plan: Plan<n>,word: Word(n)) -> Dense.Outcome<Digits.Number>:
  encode_with_at(~Bound.exact_charged,~Wide.mass,Digits.radix(),n,plan,word)

def decode(n: Nat,plan: Plan<n>,id: Digits.Number) -> Dense.Outcome<Word(n)>:
  decode_with_at(~Bound.exact_charged,~Wide.mass,Digits.radix(),n,plan,id)
