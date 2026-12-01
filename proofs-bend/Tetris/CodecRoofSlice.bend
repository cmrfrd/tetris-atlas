# Resolve one prefix once and preserve the enclosing plan's dense IDs.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecRoofBound.bend as Bound
import ./CodecRoofDense.bend as Dense
import ./CodecRoofUpper.bend as Upper
import ./CodecRowSweep.bend as Sweep
import ./CodecRowSweepWide.bend as Wide

type Slice<-n: Nat> is Data:
  Slice{suffix: Dense.Plan<n>,first: Digits.Number}

def parts(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,+base: Nat,+left: Nat,
  key: Catalog.Key,fuel: Nat,zero: Sweep.Cursor,reverse: +List<Bool>,mass: Dense.Mass) -> Dense.Outcome<Dense.Fork>:
  match mass:
    case Dense.Mass{all,Digits.NumberZero{}}:
      Dense.split_at(base,mass,weight(left,zero),Upper.Exact{Digits.NumberZero{}})
    case _:
      Dense.children_at(~count,~weight,base,left,key,fuel,zero,reverse,mass)

type Position is Data:
  Position{cursor: Dense.Cursor,first: Digits.Number}

def advance(+base: Nat,+left: Nat,+state: Sweep.Cursor,+reverse: +List<Bool>,bit: Bool,fork: Dense.Fork,
  offset: Digits.Number) -> Position:
  match bit fork:
    case False{} Dense.Fork{zero,_}:
      Position{Dense.Cursor{Sweep.step(left,state,False{}),Con{False{},reverse},zero},offset}
    case True{} Dense.Fork{zero,one}:
      Position{Dense.Cursor{Sweep.step(left,state,True{}),Con{True{},reverse},one},Digits.add_at(base,offset,Dense.kept(base,zero))}

def descend(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,+base: Nat,+steps: Nat,+left: Nat,
  prefix: Word(steps),+key: Catalog.Key,+fuel: Nat,position: Position) -> Dense.Outcome<Slice<left>>:
  match steps prefix position:
    case 0n WNil{} Position{cursor,offset}:
      Dense.Found{Slice{Dense.Plan{key,fuel,cursor},offset}}
    case 1n++r WCon{bit,rest} Position{Dense.Cursor{+state,+reverse,mass},offset}:
      +remaining = Nat.add(r,left)
      Dense.bind(Dense.Fork,Slice<left>,parts(~count,~weight,base,remaining,key,fuel,Sweep.step(remaining,state,False{}),reverse,mass),
        +fork => descend(~count,~weight,base,r,left,rest,key,fuel,advance(base,remaining,state,reverse,bit,fork,offset)))

def warm(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,base: Nat,+steps: Nat,+n: Nat,
  prefix: Word(steps),plan: Dense.Plan<Nat.add(steps,n)>) -> Dense.Outcome<Slice<n>>:
  Dense.Plan{key,fuel,root} = plan
  descend(~count,~weight,base,steps,n,prefix,key,fuel,Position{root,Digits.NumberZero{}})

def prepare(steps: Nat,n: Nat,prefix: Word(steps),plan: Dense.Plan<Nat.add(steps,n)>) -> Dense.Outcome<Slice<n>>:
  warm(~Bound.exact,~Wide.mass,Digits.radix(),steps,n,prefix,plan)

def encode_with_at(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,base: Nat,n: Nat,
  slice: Slice<n>,word: Word(n)) -> Dense.Outcome<Digits.Number>:
  Slice{Dense.Plan{key,fuel,cursor},offset} = slice
  Dense.rank_at(~count,~weight,base,n,key,fuel,cursor,word,offset)

def encode(n: Nat,slice: Slice<n>,word: Word(n)) -> Dense.Outcome<Digits.Number>:
  encode_with_at(~Bound.exact,~Wide.mass,Digits.radix(),n,slice,word)

def decode_from(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,+base: Nat,n: Nat,
  plan: Dense.Plan<n>,id: Digits.Number,offset: Digits.Number,valid: Bool) -> Dense.Outcome<Word(n)>:
  match valid:
    case False{}: Dense.Missing{}
    case True{}: Dense.decode_with_at(~count,~weight,base,n,plan,Digits.subtract_at(base,id,offset,0n))

def decode_with_at(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,+base: Nat,n: Nat,
  slice: Slice<n>,+id: Digits.Number) -> Dense.Outcome<Word(n)>:
  Slice{plan,+offset} = slice
  decode_from(~count,~weight,base,n,plan,id,offset,
    Bool.and(Digits.valid_through_at(base,11n,id),Bool.not(Digits.lt(id,offset))))

def decode(n: Nat,slice: Slice<n>,id: Digits.Number) -> Dense.Outcome<Word(n)>:
  decode_with_at(~Bound.exact,~Wide.mass,Digits.radix(),n,slice,id)
