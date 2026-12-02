# Dense roof encoding by summing only retained intervals before the word.
# A zero decision skips no words. The complete word is checked separately.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecResidual.bend as Residual
import ./CodecRoofBound.bend as Bound
import ./CodecRoofDense.bend as Dense
import ./CodecRoofUpper.bend as Upper
import ./CodecRowSweep.bend as Sweep
import ./CodecRowSweepWide.bend as Wide

def accept_leaf(offset: Digits.Number, receipt: Upper.Receipt) -> Dense.Outcome<Digits.Number>:
  match receipt:
    case Upper.Exact{Digits.NumberZero{}}: Dense.Found{offset}
    case Upper.Exact{Digits.NumberDigit{1n,Digits.NumberZero{}}}: Dense.Missing{}
    case Upper.Deferred{}: Dense.Deferred{}
    case _: Dense.Unsupported{}

def finish(~count: Dense.Counter(),key: Catalog.Key,fuel: Nat,rev: +List<Bool>,offset: Digits.Number,
  admit: Bool) -> Dense.Outcome<Digits.Number>:
  match admit:
    case False{}: Dense.Missing{}
    case True{}: accept_leaf(offset,Dense.query(~count,key,rev,fuel,False{}))

def add_kept(+base: Nat, all: Digits.Number, loss: Digits.Number, offset: Digits.Number, valid: Bool) -> Dense.Outcome<Digits.Number>:
  match valid:
    case True{}: Dense.Found{Digits.add_at(base,offset,Dense.kept(base,Dense.Mass{all,loss}))}
    case False{}: Dense.Unsupported{}

def shift(+base: Nat,+all: Digits.Number,offset: Digits.Number,receipt: Upper.Receipt) -> Dense.Outcome<Digits.Number>:
  match receipt:
    case Upper.Exact{+loss}:
      add_kept(base,all,loss,offset,Bool.and(Digits.valid_through_at(base,11n,loss),Bool.not(Digits.lt(all,loss))))
    case Upper.Deferred{}: Dense.Deferred{}
    case Upper.Unsupported{}: Dense.Unsupported{}

def rank_at(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,+base: Nat,+n: Nat,
  +key: Catalog.Key,+fuel: Nat,+cursor: Sweep.Cursor,+rev: +List<Bool>,word: Word(n),
  offset: Digits.Number) -> Dense.Outcome<Digits.Number>:
  match n word:
    case 0n WNil{}: finish(~count,key,fuel,rev,offset,Sweep.accepts(cursor))
    case 1n++k WCon{False{},tail}:
      rank_at(~count,~weight,base,k,key,fuel,Sweep.step(k,cursor,False{}),Con{False{},rev},tail,offset)
    case 1n++k WCon{True{},tail}:
      +all = weight(k,Sweep.step(k,cursor,False{}))
      Dense.bind(Digits.Number,Digits.Number,shift(base,all,offset,Dense.query(~count,key,Con{False{},rev},fuel,Digits.is_zero(all))),
        next => rank_at(~count,~weight,base,k,key,fuel,Sweep.step(k,cursor,True{}),Con{True{},rev},tail,next))

def root(+key: Catalog.Key,prefix: +List<Bool>) -> Sweep.Cursor:
  Dense.restrict(200n,Sweep.Cursor{Residual.rules(key),Residual.initial(key)},prefix)

def encode_if(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,base: Nat,n: Nat,
  +key: Catalog.Key,+prefix: +List<Bool>,fuel: Nat,word: Word(n),valid: Bool) -> Dense.Outcome<Digits.Number>:
  match valid:
    case False{}: Dense.Unsupported{}
    case True{}:
      rank_at(~count,~weight,base,n,key,fuel,root(key,prefix),List.reverse(&2,Bool,prefix),word,Digits.NumberZero{})

def encode_config(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,base: Nat,+n: Nat,config: Maybe<&2,Nat>,+prefix: +List<Bool>,fuel: Nat,word: Word(n)) -> Dense.Outcome<Digits.Number>:
  match config:
    case Some{cap}:
      encode_if(~count,~weight,base,n,Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},
        prefix,fuel,word,Nat.is_eq(Nat.add(List.length(&2,Bool,prefix),n),200n))
    case None{}: Dense.Unsupported{}

def encode_at(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,base: Nat,n: Nat,key: Catalog.Key,
  prefix: +List<Bool>,fuel: Nat,word: Word(n)) -> Dense.Outcome<Digits.Number>:
  encode_config(~count,~weight,base,n,Bound.charged_config(key,True{}),prefix,fuel,word)

def encode_with(~count: Dense.Counter(),n: Nat,key: Catalog.Key,prefix: +List<Bool>,fuel: Nat,word: Word(n)) -> Dense.Outcome<Digits.Number>:
  encode_at(~count,~Wide.mass,Digits.radix(),n,key,prefix,fuel,word)

def encode(n: Nat,key: Catalog.Key,prefix: +List<Bool>,fuel: Nat,word: Word(n)) -> Dense.Outcome<Digits.Number>:
  encode_with(~Bound.exact_charged,n,key,prefix,fuel,word)
