# Dense intervals in column-major, top-first order, with wide exclusion counts.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecResidual.bend as Residual
import ./CodecRoofBound.bend as Bound
import ./CodecRoofUpper.bend as Upper
import ./CodecRowSweep.bend as Sweep
import ./CodecRowSweepWide.bend as Wide

def Counter() -> Type:
  @+config: Catalog.Key -> @+bits: +List<Bool> -> @+budget: Nat -> Upper.Receipt

type Outcome<-D: Data> is Data:
  Found{value: D}
  Missing{}
  Deferred{}
  Unsupported{}

def lift(-D: Data, value: Maybe<&2, D>) -> Outcome<D>:
  match value:
    case None{}: Missing{}
    case Some{x}: Found{x}

def bind(-D: Data, -E: Data, value: Outcome<D>, use: @+x: D -> Outcome<E>) -> Outcome<E>:
  match value:
    case Found{+x}: use(x)
    case Missing{}: Missing{}
    case Deferred{}: Deferred{}
    case Unsupported{}: Unsupported{}

type Mass is Data:
  Mass{all: Digits.Number, removed: Digits.Number}

def kept(base: Nat, mass: Mass) -> Digits.Number:
  Mass{all,removed} = mass
  Digits.subtract_at(base,all,removed,0n)

type Fork is Data:
  Fork{zero: Mass, one: Mass}

def split_right(valid: Bool, zero: Mass, one: Mass) -> Outcome<Fork>:
  match valid:
    case False{}: Unsupported{}
    case True{}: Found{Fork{zero,one}}

def split_left(+base: Nat, valid: Bool, whole: Mass, +zero: Mass) -> Outcome<Fork>:
  match valid whole zero:
    case False{} _ _: Unsupported{}
    case True{} Mass{all,removed} Mass{+l,+d}:
      +r = Digits.subtract_at(base,all,l,0n)
      +e = Digits.subtract_at(base,removed,d,0n)
      split_right(Bool.not(Digits.lt(r,e)),zero,Mass{r,e})

def split_allowed(+base: Nat, +all: Digits.Number, +removed: Digits.Number, +left: Digits.Number, +loss: Digits.Number) -> Bool:
  Bool.and(Digits.valid_through_at(base,11n,loss),Bool.and(Bool.not(Digits.lt(all,left)),
    Bool.and(Bool.not(Digits.lt(removed,loss)),Bool.not(Digits.lt(left,loss)))))

def split_at(+base: Nat, whole: Mass, +left: Digits.Number, receipt: Upper.Receipt) -> Outcome<Fork>:
  match whole receipt:
    case _ Upper.Deferred{}: Deferred{}
    case _ Upper.Unsupported{}: Unsupported{}
    case Mass{+all,+removed} Upper.Exact{+loss}:
      split_left(base,split_allowed(base,all,removed,left,loss),whole,Mass{left,loss})

type Cursor is Data:
  Cursor{structural: Sweep.Cursor, reversed: +List<Bool>, mass: Mass}

type Plan<-n: Nat> is Data:
  Plan{key: Catalog.Key, fuel: Nat, root: Cursor}

def capacity_at(base: Nat, -n: Nat, plan: Plan<n>) -> Digits.Number:
  Plan{_,_,Cursor{_,_,counts}} = plan
  kept(base,counts)

def capacity(-n: Nat, plan: Plan<n>) -> Digits.Number:
  capacity_at(Digits.radix(),n,plan)

def restrict(remaining: Nat, cursor: Sweep.Cursor, prefix: +List<Bool>) -> Sweep.Cursor:
  match remaining prefix:
    case 1n++k Con{bit,tail}: restrict(k,Sweep.step(k,cursor,bit),tail)
    case _ _: cursor

def query(~count: Counter(), key: Catalog.Key, prefix: +List<Bool>, fuel: Nat, empty: Bool) -> Upper.Receipt:
  match empty:
    case True{}: Upper.Exact{Digits.NumberZero{}}
    case False{}: count(key,List.reverse(&2,Bool,prefix),fuel)

def setup_if(-n: Nat, key: Catalog.Key, fuel: Nat, cursor: Sweep.Cursor, prefix: +List<Bool>, mass: Mass, allowed: Bool) -> Outcome<Plan<n>>:
  match allowed:
    case False{}: Unsupported{}
    case True{}: Found{Plan{key,fuel,Cursor{cursor,prefix,mass}}}

def setup(-n: Nat, key: Catalog.Key, fuel: Nat, cursor: Sweep.Cursor, prefix: +List<Bool>, +all: Digits.Number,
  receipt: Upper.Receipt) -> Outcome<Plan<n>>:
  match receipt:
    case Upper.Deferred{}: Deferred{}
    case Upper.Unsupported{}: Unsupported{}
    case Upper.Exact{+loss}:
      setup_if(n,key,fuel,cursor,prefix,Mass{all,loss},
        Bool.and(Digits.canonical(loss),Bool.not(Digits.lt(all,loss))))

def focus_if(~count: Counter(),
  +n: Nat, +key: Catalog.Key, +prefix: +List<Bool>, +fuel: Nat, valid: Bool) -> Outcome<Plan<n>>:
  match valid:
    case False{}: Unsupported{}
    case True{}:
      +cursor = restrict(Catalog.width(key),Sweep.Cursor{Residual.rules(key),Residual.initial(key)},prefix)
      +all = Wide.mass(n,cursor)
      +reversed = List.reverse(&2,Bool,prefix)
      setup(n,key,fuel,cursor,reversed,all,query(~count,key,reversed,fuel,Digits.is_zero(all)))

# The ID is local to this prefix. A full board uses an empty prefix.
def focus_with(~count: Counter(),
  +n: Nat, +key: Catalog.Key, +prefix: +List<Bool>, fuel: Nat) -> Outcome<Plan<n>>:
  match key:
    case Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,_}:
      focus_if(~count,n,key,prefix,fuel,Nat.is_eq(Nat.add(n,List.length(&2,Bool,prefix)),200n))
    case _: Unsupported{}

def focus(n: Nat, key: Catalog.Key, prefix: +List<Bool>, fuel: Nat) -> Outcome<Plan<n>>:
  focus_with(~Bound.exact,n,key,prefix,fuel)

def compile(+key: Catalog.Key, fuel: Nat) -> Outcome<Plan<Catalog.width(key)>>:
  focus(Catalog.width(key),key,[],fuel)

def children_at(~count: Counter(), ~weight: Nat -> Sweep.Cursor -> Digits.Number, base: Nat, +n: Nat,
  key: Catalog.Key, fuel: Nat, cursor: Sweep.Cursor, reversed: +List<Bool>, whole: Mass) -> Outcome<Fork>:
  +left = weight(n,cursor)
  split_at(base,whole,left,query(~count,key,Con{False{},reversed},fuel,Digits.is_zero(left)))

def rank_fork(+base: Nat, n: Nat, cursor: Sweep.Cursor, reversed: +List<Bool>, bit: Bool, fork: Fork, offset: Digits.Number,
  visit: Cursor -> Digits.Number -> Outcome<Digits.Number>) -> Outcome<Digits.Number>:
  match bit fork:
    case False{} Fork{zero,_}:
      visit(Cursor{Sweep.step(n,cursor,False{}),Con{False{},reversed},zero},offset)
    case True{} Fork{left,one}:
      visit(Cursor{Sweep.step(n,cursor,True{}),Con{True{},reversed},one},Digits.add_at(base,offset,kept(base,left)))

def rank_at(~count: Counter(), ~weight: Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +n: Nat, +key: Catalog.Key, +fuel: Nat,
  cursor: Cursor, word: Word(n), offset: Digits.Number) -> Outcome<Digits.Number>:
  match n cursor word:
    case m Cursor{structural,_,Mass{_,Digits.NumberZero{}}} board:
      lift(Digits.Number,Wide.offset_at(base,offset,Wide.rank_at(~weight,base,m,structural,board)))
    case 0n _ WNil{}: Missing{}
    case 1n++k Cursor{+structural,+reversed,+mass} WCon{bit,tail}:
      bind(Fork,Digits.Number,children_at(~count,~weight,base,k,key,fuel,Sweep.step(k,structural,False{}),reversed,mass),
        +fork => rank_fork(base,k,structural,reversed,bit,fork,offset,
          next => amount => rank_at(~count,~weight,base,k,key,fuel,next,tail,amount)))

def prepend(-n: Nat, bit: Bool, word: Outcome<Word(n)>) -> Outcome<Word(1n+n)>:
  bind(Word(n),Word(1n+n),word,+tail => Found{WCon{bit,tail}})

def choose_branch(-n: Nat, base: Nat, inside: Bool, id: Digits.Number, left: Digits.Number,
  zero: Digits.Number -> Outcome<Word(n)>, one: Digits.Number -> Outcome<Word(n)>) -> Outcome<Word(1n+n)>:
  match inside:
    case True{}: prepend(n,False{},zero(id))
    case False{}: prepend(n,True{},one(Digits.subtract_at(base,id,left,0n)))

def choose_at(-n: Nat, base: Nat, +id: Digits.Number, +left: Digits.Number,
  zero: Digits.Number -> Outcome<Word(n)>, one: Digits.Number -> Outcome<Word(n)>) -> Outcome<Word(1n+n)>:
  choose_branch(n,base,Digits.lt(id,left),id,left,zero,one)

def select_fork(-n: Nat, +base: Nat, id: Digits.Number, fork: Fork,
  zero: Mass -> Digits.Number -> Outcome<Word(n)>, one: Mass -> Digits.Number -> Outcome<Word(n)>) -> Outcome<Word(1n+n)>:
  Fork{+l,r} = fork
  choose_at(n,base,id,kept(base,l),zero(l),one(r))

def select_at(~count: Counter(), ~weight: Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +n: Nat, +key: Catalog.Key,
  +fuel: Nat, cursor: Cursor, id: Digits.Number) -> Outcome<Word(n)>:
  match n cursor:
    case m Cursor{structural,_,Mass{_,Digits.NumberZero{}}}:
      lift(Word(m),Wide.select_at(~weight,base,m,structural,id))
    case 0n _: Missing{}
    case 1n++k Cursor{+structural,+reversed,+mass}:
      +zero = Sweep.step(k,structural,False{})
      bind(Fork,Word(1n+k),children_at(~count,~weight,base,k,key,fuel,zero,reversed,mass),
        +fork => select_fork(k,base,id,fork,
          parts => i => select_at(~count,~weight,base,k,key,fuel,Cursor{zero,Con{False{},reversed},parts},i),
          parts => i => select_at(~count,~weight,base,k,key,fuel,
            Cursor{Sweep.step(k,structural,True{}),Con{True{},reversed},parts},i)))

def encode_with_at(~count: Counter(), ~weight: Nat -> Sweep.Cursor -> Digits.Number, base: Nat, n: Nat, plan: Plan<n>,
  word: Word(n)) -> Outcome<Digits.Number>:
  Plan{key,fuel,root} = plan
  rank_at(~count,~weight,base,n,key,fuel,root,word,Digits.NumberZero{})

def encode_with(~count: Counter(), n: Nat, plan: Plan<n>, word: Word(n)) -> Outcome<Digits.Number>:
  encode_with_at(~count,~Wide.mass,Digits.radix(),n,plan,word)

def encode(n: Nat, plan: Plan<n>, word: Word(n)) -> Outcome<Digits.Number>:
  encode_with(~Bound.exact,n,plan,word)

def decode_at_if(~count: Counter(), ~weight: Nat -> Sweep.Cursor -> Digits.Number, base: Nat, n: Nat,
  plan: Plan<n>, id: Digits.Number, allowed: Bool) -> Outcome<Word(n)>:
  match plan allowed:
    case _ False{}: Missing{}
    case Plan{key,fuel,root} True{}: select_at(~count,~weight,base,n,key,fuel,root,id)

def decode_with_at(~count: Counter(), ~weight: Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +n: Nat,
  +plan: Plan<n>, +id: Digits.Number) -> Outcome<Word(n)>:
  decode_at_if(~count,~weight,base,n,plan,id,
    Bool.and(Digits.valid_through_at(base,11n,id),Digits.lt(id,capacity_at(base,n,plan))))

def decode_with(~count: Counter(), n: Nat, plan: Plan<n>, id: Digits.Number) -> Outcome<Word(n)>:
  decode_with_at(~count,~Wide.mass,Digits.radix(),n,plan,id)

def decode(n: Nat, plan: Plan<n>, id: Digits.Number) -> Outcome<Word(n)>:
  decode_with(~Bound.exact,n,plan,id)
