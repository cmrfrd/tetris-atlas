# Decode by inspecting the retained zero interval directly.
# The leaf rejects any nonzero remainder, even without a root capacity.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecRoofBound.bend as Bound
import ./CodecRoofDense.bend as Dense
import ./CodecRoofRank.bend as Rank
import ./CodecRoofUpper.bend as Upper
import ./CodecRowSweep.bend as Sweep
import ./CodecRowSweepWide.bend as Wide

def leaf(~count: Dense.Counter(),key: Catalog.Key,fuel: Nat,rev: +List<Bool>,admitted: Bool,
  id: Digits.Number) -> Dense.Outcome<Word(0n)>:
  match id:
    case Digits.NumberZero{}:
      Dense.bind(Digits.Number,Word(0n),Rank.finish(~count,key,fuel,rev,Digits.NumberZero{},admitted),_ => Dense.Found{WNil{}})
    case Digits.NumberDigit{_,_}: Dense.Missing{}

def zero_path(~weight: Nat -> Sweep.Cursor -> Digits.Number,base: Nat,n: Nat,cursor: Sweep.Cursor,
  loss: Digits.Number,id: Digits.Number,go: Digits.Number -> Dense.Outcome<Word(n)>) -> Dense.Outcome<Word(n)>:
  match loss:
    case Digits.NumberZero{}: Dense.lift(Word(n),Wide.select_at(~weight,base,n,cursor,id))
    case Digits.NumberDigit{_,_}: go(id)

def route(+base: Nat,+n: Nat,id: Digits.Number,total: Digits.Number,receipt: Upper.Receipt,
  zero: @loss: Digits.Number -> @i: Digits.Number -> Dense.Outcome<Word(n)>,
  one: Digits.Number -> Dense.Outcome<Word(n)>) -> Dense.Outcome<Word(1n+n)>:
  match receipt:
    case Upper.Exact{+loss}:
      Dense.bind(Digits.Number,Word(1n+n),Rank.shift(base,total,Digits.NumberZero{},receipt),
        cut => Dense.choose_at(n,base,id,cut,zero(loss),one))
    case Upper.Deferred{}: Dense.Deferred{}
    case Upper.Unsupported{}: Dense.Unsupported{}

def select_at(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,+state: Sweep.Cursor,+rev: +List<Bool>,
  id: Digits.Number) -> Dense.Outcome<Word(n)>:
  match n:
    case 0n: leaf(~count,key,fuel,rev,Sweep.accepts(state),id)
    case 1n++k:
      +zero = Sweep.step(k,state,False{})
      +total = weight(k,zero)
      route(base,k,id,total,Dense.query(~count,key,Con{False{},rev},fuel,Digits.is_zero(total)),
        loss => index => zero_path(~weight,base,k,zero,loss,index,
          adjusted => select_at(~count,~weight,base,k,key,fuel,zero,Con{False{},rev},adjusted)),
        adjusted => select_at(~count,~weight,base,k,key,fuel,Sweep.step(k,state,True{}),Con{True{},rev},adjusted))

def decode_if(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,+base: Nat,n: Nat,
  +key: Catalog.Key,+prefix: +List<Bool>,fuel: Nat,id: Digits.Number,shape: Bool,canonical: Bool) -> Dense.Outcome<Word(n)>:
  match shape canonical:
    case False{} _: Dense.Unsupported{}
    case True{} False{}: Dense.Missing{}
    case True{} True{}:
      select_at(~count,~weight,base,n,key,fuel,Rank.root(key,prefix),List.reverse(&2,Bool,prefix),id)

def decode_config(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,+base: Nat,+n: Nat,
  config: Maybe<&2,Nat>,+prefix: +List<Bool>,fuel: Nat,+id: Digits.Number) -> Dense.Outcome<Word(n)>:
  match config:
    case None{}: Dense.Unsupported{}
    case Some{cap}:
      decode_if(~count,~weight,base,n,Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},prefix,fuel,id,
        Nat.is_eq(Nat.add(List.length(&2,Bool,prefix),n),200n),Digits.valid_through_at(base,11n,id))

def decode_at(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,base: Nat,n: Nat,
  key: Catalog.Key,prefix: +List<Bool>,fuel: Nat,id: Digits.Number) -> Dense.Outcome<Word(n)>:
  decode_config(~count,~weight,base,n,Bound.charged_config(key,True{}),prefix,fuel,id)

def decode(n: Nat,key: Catalog.Key,prefix: +List<Bool>,fuel: Nat,id: Digits.Number) -> Dense.Outcome<Word(n)>:
  decode_at(~Bound.exact_charged,~Wide.mass,Digits.radix(),n,key,prefix,fuel,id)
