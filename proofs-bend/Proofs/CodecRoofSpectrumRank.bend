import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofRank.bend as Rank
import ../Tetris/CodecRoofSpectrum.bend as Spectrum
import ../Tetris/CodecRoofSpectrumCache.bend as Cache
import ../Tetris/CodecRoofSpectrumRank.bend as Cached
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecRoofSpectrumCache.bend as MemoProof
import ./CodecRoofSpectrumCacheLaws.bend as Memo
import ./CodecRoofSpectrumRankLaws.bend as Laws

def demand(empty: Bool,share: Bool,+cache: Maybe<&2,Spectrum.Plan>,+cap: Nat,+fuel: Nat,+rev: +List<Bool>,
  ready: Memo.Ready(cap,fuel,cache)) ->
  Memo.Checked(cap,fuel,Cached.demand(empty,share,cache,cap,fuel,rev),
    Dense.query(~Bound.exact_charged,Cache.key(cap),rev,fuel,empty)):
  match empty:
    case True{}: (ready,{==})
    case False{}:
      Memo.codec_roof_spectrum_cache_count_exact(share,cache,Digits.lower_quota(),Digits.upper_quota(),
        cap,fuel,List.reverse(&2,Bool,rev),ready)

def bind(+result: Dense.Outcome<Digits.Number>,-left: @+i: Digits.Number -> Dense.Outcome<Digits.Number>,
  -right: @+i: Digits.Number -> Dense.Outcome<Digits.Number>,
  agrees: @+i: Digits.Number -> {left(i) == right(i) : Dense.Outcome<Digits.Number>}) ->
  {Dense.bind(Digits.Number,Digits.Number,result,left) ==
    Dense.bind(Digits.Number,Digits.Number,result,right) : Dense.Outcome<Digits.Number>}:
  match result:
    case Dense.Found{+i}: agrees(i)
    case Dense.Missing{}: {==}
    case Dense.Deferred{}: {==}
    case Dense.Unsupported{}: {==}

def follow(+base: Nat,+all: Digits.Number,+offset: Digits.Number,+cap: Nat,+fuel: Nat,+looked: Cache.Lookup,
  +wanted: Upper.Receipt,
  -left: @+cache: Maybe<&2,Spectrum.Plan> -> @+i: Digits.Number -> Dense.Outcome<Digits.Number>,
  -right: @+i: Digits.Number -> Dense.Outcome<Digits.Number>,
  checked: Memo.Checked(cap,fuel,looked,wanted),
  agrees: @+saved: Maybe<&2,Spectrum.Plan> -> @ready: Memo.Ready(cap,fuel,saved) -> @+i: Digits.Number ->
    {left(saved,i) == right(i) : Dense.Outcome<Digits.Number>}) ->
  {Cached.follow(base,all,offset,looked,left) ==
    Dense.bind(Digits.Number,Digits.Number,Rank.shift(base,all,offset,wanted),right) : Dense.Outcome<Digits.Number>}:
  match looked:
    case Cache.Looked{+saved,+receipt}:
      (ready,same) = checked
      %Equal.sym(Upper.Receipt,receipt,wanted,same) :
        {Dense.bind(Digits.Number,Digits.Number,Rank.shift(base,all,offset,_),left(saved)) ==
          Dense.bind(Digits.Number,Digits.Number,Rank.shift(base,all,offset,wanted),right) : Dense.Outcome<Digits.Number>}
      bind(Rank.shift(base,all,offset,wanted),left(saved),right,agrees(saved,ready))

def Laws.codec_roof_spectrum_rank_walk_exact(weight,base,n,cap,fuel,cursor,rev,word,cache,offset,ready):
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{},tail}:
      Laws.codec_roof_spectrum_rank_walk_exact(~weight,base,k,cap,fuel,Sweep.step(k,cursor,False{}),
        Con{False{},rev},tail,cache,offset,ready)
    case 1n++k WCon{True{},+tail}:
      +all = weight(k,Sweep.step(k,cursor,False{}))
      +empty = Digits.is_zero(all)
      +share = Cached.can_share(k)
      +zero : +List<Bool> = Con{False{},rev}
      +one : +List<Bool> = Con{True{},rev}
      +next = Sweep.step(k,cursor,True{})
      follow(base,all,offset,cap,fuel,Cached.demand(empty,share,cache,cap,fuel,zero),
        Dense.query(~Bound.exact_charged,Cache.key(cap),zero,fuel,empty),
        saved => i => Cached.rank_at(~weight,base,k,cap,fuel,next,one,tail,saved,i),
        i => Rank.rank_at(~Bound.exact_charged,~weight,base,k,Cache.key(cap),fuel,next,one,tail,i),
        demand(empty,share,cache,cap,fuel,zero,ready),
        saved => proof => i => Laws.codec_roof_spectrum_rank_walk_exact(~weight,base,k,cap,fuel,next,one,tail,saved,i,proof))

def encode_if(~weight: Nat -> Sweep.Cursor -> Digits.Number,+base: Nat,+n: Nat,+cap: Nat,+prefix: +List<Bool>,+fuel: Nat,
  +word: Word(n),fits: Bool) ->
  {Cached.encode_if(~weight,base,n,cap,prefix,fuel,word,fits) ==
    Rank.encode_if(~Bound.exact_charged,~weight,base,n,Cache.key(cap),prefix,fuel,word,fits) : Dense.Outcome<Digits.Number>}:
  match fits:
    case False{}: {==}
    case True{}:
      Laws.codec_roof_spectrum_rank_walk_exact(~weight,base,n,cap,fuel,Rank.root(Cache.key(cap),prefix),
        List.reverse(&2,Bool,prefix),word,None{},Digits.NumberZero{},Unit{})

def encode_config(~weight: Nat -> Sweep.Cursor -> Digits.Number,+base: Nat,+n: Nat,+config: Maybe<&2,Nat>,
  +prefix: +List<Bool>,+fuel: Nat,+word: Word(n)) ->
  {Cached.encode_config(~weight,base,n,config,prefix,fuel,word) ==
    Rank.encode_config(~Bound.exact_charged,~weight,base,n,config,prefix,fuel,word) : Dense.Outcome<Digits.Number>}:
  match config:
    case Some{cap}:
      encode_if(~weight,base,n,cap,prefix,fuel,word,Nat.is_eq(Nat.add(List.length(&2,Bool,prefix),n),200n))
    case None{}: {==}

def Laws.codec_roof_spectrum_encode_exact(weight,base,n,key,prefix,fuel,word):
  encode_config(~weight,base,n,Bound.charged_config(key,True{}),prefix,fuel,word)
