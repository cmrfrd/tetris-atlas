# Sparse roof ranking with one reusable spectrum on the large-product route.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecRoofBound.bend as Bound
import ./CodecRoofDense.bend as Dense
import ./CodecRoofRank.bend as Rank
import ./CodecRoofSpectrum.bend as Spectrum
import ./CodecRoofSpectrumCache.bend as Cache
import ./CodecRoofUpper.bend as Upper
import ./CodecRowSweep.bend as Sweep
import ./CodecRowSweepWide.bend as Wide

def can_share(remaining: Nat) -> Bool:
  Nat.is_lt(Nat.mod(remaining,20n),12n)

def demand(empty: Bool,share: Bool,cache: Maybe<&2,Spectrum.Plan>,cap: Nat,fuel: Nat,rev: +List<Bool>) -> Cache.Lookup:
  match empty:
    case True{}: Cache.Looked{cache,Upper.Exact{Digits.NumberZero{}}}
    case False{}: Cache.count(share,cache,cap,fuel,List.reverse(&2,Bool,rev))

def follow(base: Nat,all: Digits.Number,offset: Digits.Number,looked: Cache.Lookup,
  next: @+cache: Maybe<&2,Spectrum.Plan> -> @+i: Digits.Number -> Dense.Outcome<Digits.Number>) -> Dense.Outcome<Digits.Number>:
  Cache.Looked{cache,receipt} = looked
  Dense.bind(Digits.Number,Digits.Number,Rank.shift(base,all,offset,receipt),next(cache))

def rank_at(~weight: Nat -> Sweep.Cursor -> Digits.Number,+base: Nat,+n: Nat,+cap: Nat,+fuel: Nat,
  +cursor: Sweep.Cursor,+rev: +List<Bool>,word: Word(n),cache: Maybe<&2,Spectrum.Plan>,
  offset: Digits.Number) -> Dense.Outcome<Digits.Number>:
  match n word:
    case 0n WNil{}:
      Rank.finish(~Bound.exact_charged,Cache.key(cap),fuel,rev,offset,Sweep.accepts(cursor))
    case 1n++k WCon{False{},tail}:
      rank_at(~weight,base,k,cap,fuel,Sweep.step(k,cursor,False{}),Con{False{},rev},tail,cache,offset)
    case 1n++k WCon{True{},tail}:
      +all = weight(k,Sweep.step(k,cursor,False{}))
      follow(base,all,offset,demand(Digits.is_zero(all),can_share(k),cache,cap,fuel,Con{False{},rev}),
        +saved => i => rank_at(~weight,base,k,cap,fuel,Sweep.step(k,cursor,True{}),Con{True{},rev},tail,saved,i))

def encode_if(~weight: Nat -> Sweep.Cursor -> Digits.Number,base: Nat,n: Nat,+cap: Nat,
  +prefix: +List<Bool>,fuel: Nat,word: Word(n),fits: Bool) -> Dense.Outcome<Digits.Number>:
  match fits:
    case False{}: Dense.Unsupported{}
    case True{}:
      rank_at(~weight,base,n,cap,fuel,Rank.root(Cache.key(cap),prefix),List.reverse(&2,Bool,prefix),word,None{},Digits.NumberZero{})

def encode_config(~weight: Nat -> Sweep.Cursor -> Digits.Number,base: Nat,+n: Nat,config: Maybe<&2,Nat>,
  +prefix: +List<Bool>,fuel: Nat,word: Word(n)) -> Dense.Outcome<Digits.Number>:
  match config:
    case Some{cap}:
      encode_if(~weight,base,n,cap,prefix,fuel,word,Nat.is_eq(Nat.add(List.length(&2,Bool,prefix),n),200n))
    case None{}: Dense.Unsupported{}

def encode_at(~weight: Nat -> Sweep.Cursor -> Digits.Number,base: Nat,n: Nat,key: Catalog.Key,
  prefix: +List<Bool>,fuel: Nat,word: Word(n)) -> Dense.Outcome<Digits.Number>:
  encode_config(~weight,base,n,Bound.charged_config(key,True{}),prefix,fuel,word)

def encode(n: Nat,key: Catalog.Key,prefix: +List<Bool>,fuel: Nat,word: Word(n)) -> Dense.Outcome<Digits.Number>:
  encode_at(~Wide.mass,Digits.radix(),n,key,prefix,fuel,word)
