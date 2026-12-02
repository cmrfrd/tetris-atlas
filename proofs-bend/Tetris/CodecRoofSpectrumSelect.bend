# Sparse roof selection with the same one-plan adaptive spectrum cache as rank.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecRoofBound.bend as Bound
import ./CodecRoofDense.bend as Dense
import ./CodecRoofRank.bend as Rank
import ./CodecRoofSelect.bend as Select
import ./CodecRoofSpectrum.bend as Spectrum
import ./CodecRoofSpectrumCache.bend as Cache
import ./CodecRowSweep.bend as Sweep
import ./CodecRowSweepWide.bend as Wide

def follow(n: Nat,base: Nat,id: Digits.Number,total: Digits.Number,looked: Cache.Lookup,
  zero: @+cache: Maybe<&2,Spectrum.Plan> -> @loss: Digits.Number -> @i: Digits.Number -> Dense.Outcome<Word(n)>,
  one: @+cache: Maybe<&2,Spectrum.Plan> -> @i: Digits.Number -> Dense.Outcome<Word(n)>) -> Dense.Outcome<Word(1n+n)>:
  Cache.Looked{+cache,receipt} = looked
  Select.route(base,n,id,total,receipt,zero(cache),one(cache))

def select_at(~weight: Nat -> Sweep.Cursor -> Digits.Number,+base: Nat,+n: Nat,+cap: Nat,+fuel: Nat,
  +state: Sweep.Cursor,+rev: +List<Bool>,cache: Maybe<&2,Spectrum.Plan>,id: Digits.Number) -> Dense.Outcome<Word(n)>:
  match n:
    case 0n: Select.leaf(~Bound.exact_charged,Cache.key(cap),fuel,rev,Sweep.accepts(state),id)
    case 1n++k:
      +zero = Sweep.step(k,state,False{})
      +total = weight(k,zero)
      follow(k,base,id,total,Cache.demand(Digits.is_zero(total),Cache.can_share(k),cache,cap,fuel,Con{False{},rev}),
        +saved => loss => index => Select.zero_path(~weight,base,k,zero,loss,index,
          adjusted => select_at(~weight,base,k,cap,fuel,zero,Con{False{},rev},saved,adjusted)),
        +saved => adjusted => select_at(~weight,base,k,cap,fuel,Sweep.step(k,state,True{}),Con{True{},rev},saved,adjusted))

def decode_if(~weight: Nat -> Sweep.Cursor -> Digits.Number,base: Nat,n: Nat,+cap: Nat,
  +prefix: +List<Bool>,fuel: Nat,id: Digits.Number,shape: Bool,canonical: Bool) -> Dense.Outcome<Word(n)>:
  match shape canonical:
    case False{} _: Dense.Unsupported{}
    case True{} False{}: Dense.Missing{}
    case True{} True{}:
      select_at(~weight,base,n,cap,fuel,Rank.root(Cache.key(cap),prefix),List.reverse(&2,Bool,prefix),None{},id)

def decode_config(~weight: Nat -> Sweep.Cursor -> Digits.Number,+base: Nat,+n: Nat,config: Maybe<&2,Nat>,
  +prefix: +List<Bool>,fuel: Nat,+id: Digits.Number) -> Dense.Outcome<Word(n)>:
  match config:
    case None{}: Dense.Unsupported{}
    case Some{cap}:
      decode_if(~weight,base,n,cap,prefix,fuel,id,Nat.is_eq(Nat.add(List.length(&2,Bool,prefix),n),200n),
        Digits.valid_through_at(base,11n,id))

def decode_at(~weight: Nat -> Sweep.Cursor -> Digits.Number,base: Nat,n: Nat,key: Catalog.Key,
  prefix: +List<Bool>,fuel: Nat,id: Digits.Number) -> Dense.Outcome<Word(n)>:
  decode_config(~weight,base,n,Bound.charged_config(key,True{}),prefix,fuel,id)

def decode(n: Nat,key: Catalog.Key,prefix: +List<Bool>,fuel: Nat,id: Digits.Number) -> Dense.Outcome<Word(n)>:
  decode_at(~Wide.mass,Digits.radix(),n,key,prefix,fuel,id)
