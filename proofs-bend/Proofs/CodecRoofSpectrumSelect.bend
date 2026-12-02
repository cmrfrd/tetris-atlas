import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofRank.bend as Rank
import ../Tetris/CodecRoofSelect.bend as Select
import ../Tetris/CodecRoofSpectrum.bend as Spectrum
import ../Tetris/CodecRoofSpectrumCache.bend as Cache
import ../Tetris/CodecRoofSpectrumSelect.bend as Cached
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecRoofSpectrumCache.bend as MemoProof
import ./CodecRoofSpectrumCacheLaws.bend as Memo
import ./CodecRoofSpectrumSelectLaws.bend as Laws

def zero_path(~weight: Nat -> Sweep.Cursor -> Digits.Number,+base: Nat,+n: Nat,+zero: Sweep.Cursor,
  loss: Digits.Number,+id: Digits.Number,-left: Digits.Number -> Dense.Outcome<Word(n)>,
  -right: Digits.Number -> Dense.Outcome<Word(n)>,
  child: {left(id) == right(id) : Dense.Outcome<Word(n)>}) ->
  {Select.zero_path(~weight,base,n,zero,loss,id,left) ==
    Select.zero_path(~weight,base,n,zero,loss,id,right) : Dense.Outcome<Word(n)>}:
  match loss:
    case Digits.NumberZero{}: {==}
    case Digits.NumberDigit{_,_}: child

def choose(+n: Nat,+base: Nat,inside: Bool,+id: Digits.Number,+cut: Digits.Number,
  -z1: Digits.Number -> Dense.Outcome<Word(n)>,-z2: Digits.Number -> Dense.Outcome<Word(n)>,
  -o1: Digits.Number -> Dense.Outcome<Word(n)>,-o2: Digits.Number -> Dense.Outcome<Word(n)>,
  zero: {z1(id) == z2(id) : Dense.Outcome<Word(n)>},
  one: @+i: Digits.Number -> {o1(i) == o2(i) : Dense.Outcome<Word(n)>}) ->
  {Dense.choose_branch(n,base,inside,id,cut,z1,o1) ==
    Dense.choose_branch(n,base,inside,id,cut,z2,o2) : Dense.Outcome<Word(1n+n)>}:
  match inside:
    case True{}:
      Equal.cong(Dense.Outcome<Word(n)>,Dense.Outcome<Word(1n+n)>,w => Dense.prepend(n,False{},w),z1(id),z2(id),zero)
    case False{}:
      +i = Digits.subtract_at(base,id,cut,0n)
      Equal.cong(Dense.Outcome<Word(n)>,Dense.Outcome<Word(1n+n)>,w => Dense.prepend(n,True{},w),o1(i),o2(i),one(i))

def cut_result(+n: Nat,+base: Nat,+id: Digits.Number,result: Dense.Outcome<Digits.Number>,
  -z1: Digits.Number -> Dense.Outcome<Word(n)>,-z2: Digits.Number -> Dense.Outcome<Word(n)>,
  -o1: Digits.Number -> Dense.Outcome<Word(n)>,-o2: Digits.Number -> Dense.Outcome<Word(n)>,
  zero: {z1(id) == z2(id) : Dense.Outcome<Word(n)>},
  one: @+i: Digits.Number -> {o1(i) == o2(i) : Dense.Outcome<Word(n)>}) ->
  {Dense.bind(Digits.Number,Word(1n+n),result,cut => Dense.choose_at(n,base,id,cut,z1,o1)) ==
    Dense.bind(Digits.Number,Word(1n+n),result,cut => Dense.choose_at(n,base,id,cut,z2,o2)) : Dense.Outcome<Word(1n+n)>}:
  match result:
    case Dense.Found{+cut}: choose(n,base,Digits.lt(id,cut),id,cut,z1,z2,o1,o2,zero,one)
    case Dense.Missing{}: {==}
    case Dense.Deferred{}: {==}
    case Dense.Unsupported{}: {==}

def route(+n: Nat,+base: Nat,+id: Digits.Number,+total: Digits.Number,+receipt: Upper.Receipt,
  -z1: @loss: Digits.Number -> @i: Digits.Number -> Dense.Outcome<Word(n)>,
  -z2: @loss: Digits.Number -> @i: Digits.Number -> Dense.Outcome<Word(n)>,
  -o1: Digits.Number -> Dense.Outcome<Word(n)>,-o2: Digits.Number -> Dense.Outcome<Word(n)>,
  zero: @+loss: Digits.Number -> {z1(loss,id) == z2(loss,id) : Dense.Outcome<Word(n)>},
  one: @+i: Digits.Number -> {o1(i) == o2(i) : Dense.Outcome<Word(n)>}) ->
  {Select.route(base,n,id,total,receipt,z1,o1) == Select.route(base,n,id,total,receipt,z2,o2) : Dense.Outcome<Word(1n+n)>}:
  match receipt:
    case Upper.Exact{+loss}:
      cut_result(n,base,id,Rank.shift(base,total,Digits.NumberZero{},receipt),z1(loss),z2(loss),o1,o2,zero(loss),one)
    case Upper.Deferred{}: {==}
    case Upper.Unsupported{}: {==}

def follow(~weight: Nat -> Sweep.Cursor -> Digits.Number,+n: Nat,+base: Nat,+id: Digits.Number,+total: Digits.Number,+zero: Sweep.Cursor,
  +cap: Nat,+fuel: Nat,+looked: Cache.Lookup,+expected: Upper.Receipt,
  -z1: @+saved: Maybe<&2,Spectrum.Plan> -> @i: Digits.Number -> Dense.Outcome<Word(n)>,
  -z2: Digits.Number -> Dense.Outcome<Word(n)>,
  -o1: @+saved: Maybe<&2,Spectrum.Plan> -> @i: Digits.Number -> Dense.Outcome<Word(n)>,
  -o2: Digits.Number -> Dense.Outcome<Word(n)>,
  checked: Memo.Checked(cap,fuel,looked,expected),
  yes: @+saved: Maybe<&2,Spectrum.Plan> -> @ready: Memo.Ready(cap,fuel,saved) -> {z1(saved,id) == z2(id) : Dense.Outcome<Word(n)>},
  no: @+saved: Maybe<&2,Spectrum.Plan> -> @ready: Memo.Ready(cap,fuel,saved) -> @+i: Digits.Number ->
    {o1(saved,i) == o2(i) : Dense.Outcome<Word(n)>}) ->
  {Cached.follow(n,base,id,total,looked,+cache => loss => i => Select.zero_path(~weight,base,n,zero,loss,i,z1(cache)),o1) ==
    Select.route(base,n,id,total,expected,loss => i => Select.zero_path(~weight,base,n,zero,loss,i,z2),o2) : Dense.Outcome<Word(1n+n)>}:
  match looked:
    case Cache.Looked{+saved,+receipt}:
      (+ready,same) = checked
      -left : Digits.Number -> Digits.Number -> Dense.Outcome<Word(n)> =
        loss => i => Select.zero_path(~weight,base,n,zero,loss,i,z1(saved))
      -right : Digits.Number -> Digits.Number -> Dense.Outcome<Word(n)> =
        loss => i => Select.zero_path(~weight,base,n,zero,loss,i,z2)
      %Equal.sym(Upper.Receipt,receipt,expected,same) :
        {Select.route(base,n,id,total,_,left,o1(saved)) ==
          Select.route(base,n,id,total,expected,right,o2) : Dense.Outcome<Word(1n+n)>}
      route(n,base,id,total,expected,left,right,o1(saved),o2,
        +loss => zero_path(~weight,base,n,zero,loss,id,z1(saved),z2,yes(saved,ready)),no(saved,ready))

def Laws.codec_roof_spectrum_select_walk_exact(weight,base,n,cap,fuel,cursor,rev,cache,id,ready):
  match n:
    case 0n: {==}
    case 1n++k:
      +zero = Sweep.step(k,cursor,False{})
      +one = Sweep.step(k,cursor,True{})
      +rz : +List<Bool> = Con{False{},rev}
      +ro : +List<Bool> = Con{True{},rev}
      +total = weight(k,zero)
      +empty = Digits.is_zero(total)
      +share = Cache.can_share(k)
      follow(~weight,k,base,id,total,zero,cap,fuel,Cache.demand(empty,share,cache,cap,fuel,rz),
        Dense.query(~Bound.exact_charged,Cache.key(cap),rz,fuel,empty),
        +saved => i => Cached.select_at(~weight,base,k,cap,fuel,zero,rz,saved,i),
        i => Select.select_at(~Bound.exact_charged,~weight,base,k,Cache.key(cap),fuel,zero,rz,i),
        +saved => i => Cached.select_at(~weight,base,k,cap,fuel,one,ro,saved,i),
        i => Select.select_at(~Bound.exact_charged,~weight,base,k,Cache.key(cap),fuel,one,ro,i),
        Memo.codec_roof_spectrum_cache_query_exact(empty,share,cache,cap,fuel,rz,ready),
        +saved => checked => Laws.codec_roof_spectrum_select_walk_exact(~weight,base,k,cap,fuel,zero,rz,saved,id,checked),
        +saved => checked => +i => Laws.codec_roof_spectrum_select_walk_exact(~weight,base,k,cap,fuel,one,ro,saved,i,checked))

def decode_if(~weight: Nat -> Sweep.Cursor -> Digits.Number,+base: Nat,+n: Nat,+cap: Nat,+prefix: +List<Bool>,
  +fuel: Nat,+id: Digits.Number,shape: Bool,canonical: Bool) ->
  {Cached.decode_if(~weight,base,n,cap,prefix,fuel,id,shape,canonical) ==
    Select.decode_if(~Bound.exact_charged,~weight,base,n,Cache.key(cap),prefix,fuel,id,shape,canonical) : Dense.Outcome<Word(n)>}:
  match shape canonical:
    case False{} _: {==}
    case True{} False{}: {==}
    case True{} True{}:
      Laws.codec_roof_spectrum_select_walk_exact(~weight,base,n,cap,fuel,Rank.root(Cache.key(cap),prefix),
        List.reverse(&2,Bool,prefix),None{},id,Unit{})

def decode_config(~weight: Nat -> Sweep.Cursor -> Digits.Number,+base: Nat,+n: Nat,+config: Maybe<&2,Nat>,
  +prefix: +List<Bool>,+fuel: Nat,+id: Digits.Number) ->
  {Cached.decode_config(~weight,base,n,config,prefix,fuel,id) ==
    Select.decode_config(~Bound.exact_charged,~weight,base,n,config,prefix,fuel,id) : Dense.Outcome<Word(n)>}:
  match config:
    case None{}: {==}
    case Some{cap}:
      decode_if(~weight,base,n,cap,prefix,fuel,id,Nat.is_eq(Nat.add(List.length(&2,Bool,prefix),n),200n),
        Digits.valid_through_at(base,11n,id))

def Laws.codec_roof_spectrum_decode_exact(weight,base,n,key,prefix,fuel,id):
  decode_config(~weight,base,n,Bound.charged_config(key,True{}),prefix,fuel,id)
