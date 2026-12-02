import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecPrefix.bend as Join
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecCapCarrier.bend as CutProof
import ./CodecCapGeometryLaws.bend as Cut
import ./CodecFreeCatalog.bend as CatalogProof
import ./CodecFreeCatalogLaws.bend as Leaf
import ./CodecFreeCountLaws.bend as Laws
import ./CodecFreeEncoded.bend as EncodedProof
import ./CodecFreeEncodedLaws.bend as Encoded
import ./CodecFreeHistoryCopiesLaws.bend as Copies
import ./CodecFreeHistoryLaws.bend as History
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecRowSweepNativeFree.bend as FreeProof
import ./CodecRowSweepNativeFreeLaws.bend as NativeFree
import ./CodecRowSweepReferenceCount.bend as Reference
import ./CodecRowSweepRestoredLaws.bend as Restored
import ./CodecRowSweepSuffixPopulationLaws.bend as Suffix
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepWordsLaws.bend as Layout
import ./CodecWordPopulationLaws.bend as Words

def raw(+query: Reference.Query) -> +List<Word(Reference.width(query))>:
  Reference.Query{+seen,+bottom,+suffix,_,_,_,upper,state} = query
  match state:
    case Residual.Rejected{}: []
    case Residual.Live{common,occupied,current,left,residue}:
      +open = {1n+bottom : Nat}
      +rows = Nat.add(seen,open)
      +key = Reference.key(query)
      +radix = Native.select(Native.catalog_remainder(key))
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      Suffix.strip(seen,open,Nat.mul(suffix,rows),upper,Encoded.encode(rows,suffix,NativeFree.histories(rows,suffix,radix,factors)))

def boards(+size: Nat,+query: Reference.Query) -> +List<Word(size)>:
  Reference.fit_items(size,Reference.width(query),raw(query))

def Disabled(+seen: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,state: Residual.State) -> Data:
  match state:
    case Residual.Rejected{}: Empty
    case Residual.Live{common,occupied,current,left,residue}:
      +rows = Nat.add(seen,1n+bottom)
      {Call.tracks(rows,bottom,current,left,Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)) == False{} : Bool}

def Ready(+query: Reference.Query) -> Data:
  Reference.Query{seen,bottom,suffix,_,_,_,_,state} = query
  +key = Reference.key(query)
  Sigma<&2,&2,{Catalog.valid(key) == True{} : Bool},_ =>
    Sigma<&2,&2,{Native.reached(key,Reference.prefix(query)) == state : Residual.State},_ =>
      Disabled(seen,bottom,suffix,key,state)>>

def Readout(+query: Reference.Query,+word: Word(Reference.width(query))) -> Data:
  {Words.copies(Reference.width(query),word,raw(query)) ==
    Codec.size(Words.read_word(~Reference.Query,~Reference.rule,Reference.width(query),query,word)) : Nat}

def leaf_at(+seen: Nat,+bottom: Nat,+suffix: Nat,+playable: Nat,+cap: Nat,
  +done: +List<Word(Nat.add(seen,1n+bottom))>,+upper: Word(seen),+state: Residual.State,
  +lower: Word(1n+bottom),+rest: Word(Nat.mul(suffix,Nat.add(seen,1n+bottom))),
  valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool},
  exact: {Native.reached(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap),
    Live.prefix_bits(Nat.add(seen,1n+bottom),seen,done,upper)) == state : Residual.State}) ->
  Leaf.AtLeaf(Nat.add(seen,1n+bottom),bottom,suffix,Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap),
    Restored.word(seen,1n+bottom,suffix,upper,lower,rest),
    Codec.collect(Nat.add(1n+bottom,Nat.mul(suffix,Nat.add(seen,1n+bottom))),
      Words.seen(Route.grow(Live.prefix_bits(Nat.add(seen,1n+bottom),seen,done,upper),Words.Root{})),
      Join.join(1n+bottom,Nat.mul(suffix,Nat.add(seen,1n+bottom)),lower,rest)),state):
  +rows = Nat.add(seen,1n+bottom)
  +tail = Nat.mul(suffix,rows)
  +key = Live.key(rows,suffix,done,playable,cap)
  +word = Restored.word(seen,1n+bottom,suffix,upper,lower,rest)
  +bits = Codec.collect(Nat.add(1n+bottom,tail),Words.seen(Route.grow(Live.prefix_bits(rows,seen,done,upper),Words.Root{})),
    Join.join(1n+bottom,tail,lower,rest))
  %exact : Leaf.AtLeaf(rows,bottom,suffix,key,word,bits,_)
  Leaf.codec_free_catalog_leaf_occurrence(seen,bottom,suffix,playable,cap,done,upper,lower,rest,valid)

def split_occurrence(+seen: Nat,+bottom: Nat,+suffix: Nat,+playable: Nat,+cap: Nat,
  +done: +List<Word(Nat.add(seen,1n+bottom))>,+upper: Word(seen),state: Residual.State,
  +lower: Word(1n+bottom),+rest: Word(Nat.mul(suffix,Nat.add(seen,1n+bottom))),
  ready: Ready(Reference.Query{seen,bottom,suffix,playable,cap,done,upper,state})) ->
  Readout(Reference.Query{seen,bottom,suffix,playable,cap,done,upper,state},
    Join.join(1n+bottom,Nat.mul(suffix,Nat.add(seen,1n+bottom)),lower,rest)):
  match state:
    case Residual.Rejected{}:
      (_,(_,dead)) = ready
      Empty.absurd(Readout(Reference.Query{seen,bottom,suffix,playable,cap,done,upper,Residual.Rejected{}},
        Join.join(1n+bottom,Nat.mul(suffix,Nat.add(seen,1n+bottom)),lower,rest)),dead)
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      (valid,(exact,disabled)) = ready
      +state : Residual.State = Residual.Live{common,occupied,current,left,residue}
      +query : Reference.Query = Reference.Query{seen,bottom,suffix,playable,cap,done,upper,state}
      +open = {1n+bottom : Nat}
      +rows = Nat.add(seen,open)
      +tail = Nat.mul(suffix,rows)
      +key = Reference.key(query)
      +radix = Native.select(Native.catalog_remainder(key))
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +items = NativeFree.histories(rows,suffix,radix,factors)
      +full = Nat.mul(1n+suffix,rows)
      +packed = Encoded.encode(rows,suffix,items)
      +suffix_word = Join.join(open,tail,lower,rest)
      +restored = Suffix.restore(seen,open,tail,upper,suffix_word)
      +physical = Restored.word(seen,open,suffix,upper,lower,rest)
      +saved = Words.seen(Route.grow(Reference.prefix(query),Words.Root{}))
      +bits = Codec.collect(Nat.add(open,tail),saved,suffix_word)
      +target = Codec.size(Words.read_word(~Reference.Query,~Reference.rule,Reference.width(query),query,suffix_word))
      +restore = Suffix.codec_row_sweep_suffix_restore(seen,open,tail,upper,lower,rest)
      Equal.trans(Nat,Words.copies(Reference.width(query),suffix_word,raw(query)),Words.copies(full,restored,packed),target,
        Suffix.codec_row_sweep_suffix_occurrences(seen,open,tail,upper,packed,suffix_word),
        Equal.trans(Nat,Words.copies(full,restored,packed),Words.copies(full,physical,packed),target,
          Equal.cong(Word(full),Nat,w => Words.copies(full,w,packed),restored,physical,restore),
          Equal.trans(Nat,Words.copies(full,physical,packed),Copies.copies(suffix,Layout.decode(rows,1n+suffix,physical),items),target,
            Encoded.codec_free_encoded_occurrences(suffix,rows,EncodedProof.uncapped(Trace.factor_context(Native.quota(radix),factors)),physical,items,
              EncodedProof.histories_supported(rows,suffix,radix,factors)),
            Equal.trans(Nat,Copies.copies(suffix,Layout.decode(rows,1n+suffix,physical),items),Codec.size(Catalog.structural(key,bits)),target,
              leaf_at(seen,bottom,suffix,playable,cap,done,upper,state,lower,rest,valid,exact)(disabled),
              Equal.cong(+List<Bool>,Nat,x => Codec.size(Catalog.structural(key,x)),bits,
                List.append(&2,Bool,Codec.collect(Nat.add(open,tail),[],suffix_word),saved),
                Reference.append_collect(Nat.add(open,tail),suffix_word,[],saved))))))

def from_cut(+seen: Nat,+bottom: Nat,+suffix: Nat,+playable: Nat,+cap: Nat,
  +done: +List<Word(Nat.add(seen,1n+bottom))>,+upper: Word(seen),+state: Residual.State,
  +word: Word(Nat.add(1n+bottom,Nat.mul(suffix,Nat.add(seen,1n+bottom)))),
  ready: Ready(Reference.Query{seen,bottom,suffix,playable,cap,done,upper,state}),
  cut: Cut.Cut<1n+bottom,Nat.mul(suffix,Nat.add(seen,1n+bottom))>,
  same: {CutProof.join_cut(1n+bottom,Nat.mul(suffix,Nat.add(seen,1n+bottom)),cut) == word :
    Word(Nat.add(1n+bottom,Nat.mul(suffix,Nat.add(seen,1n+bottom))))}) ->
  Readout(Reference.Query{seen,bottom,suffix,playable,cap,done,upper,state},word):
  match cut:
    case Cut.Cut{lower,rest}:
      %same : Readout(Reference.Query{seen,bottom,suffix,playable,cap,done,upper,state},_)
      split_occurrence(seen,bottom,suffix,playable,cap,done,upper,state,lower,rest,ready)

def exact_width(+query: Reference.Query,+word: Word(Reference.width(query)),ready: Ready(query)) ->
  {Words.copies(Reference.width(query),word,boards(Reference.width(query),query)) ==
    Codec.size(Words.read_word(~Reference.Query,~Reference.rule,Reference.width(query),query,word)) : Nat}:
  match query:
    case Reference.Query{+seen,+bottom,+suffix,+playable,+cap,+done,+upper,+state}:
      +query : Reference.Query = Reference.Query{seen,bottom,suffix,playable,cap,done,upper,state}
      +n = Reference.width(query)
      +items = raw(query)
      +out = boards(n,query)
      +target = Codec.size(Words.read_word(~Reference.Query,~Reference.rule,n,query,word))
      +open = {1n+bottom : Nat}
      +tail = Nat.mul(suffix,Nat.add(seen,open))
      Equal.trans(Nat,Words.copies(n,word,out),Words.copies(n,word,items),target,
        Equal.cong(+List<Word(n)>,Nat,Words.copies(n,word),out,items,Reference.same_items(n,items)),
        from_cut(seen,bottom,suffix,playable,cap,done,upper,state,word,ready,
          Cut.cut_word(open,tail,word),CutProof.join_restores(open,tail,word)))

def known(+size: Nat,+query: Reference.Query,+word: Word(size),fit: {size == Reference.width(query) : Nat},ready: Ready(query)) ->
  {Words.copies(size,word,boards(size,query)) == Codec.size(Words.read_word(~Reference.Query,~Reference.rule,size,query,word)) : Nat}:
  observe : @+w: Word(size) -> {Words.copies(size,w,boards(size,query)) == Codec.size(Words.read_word(~Reference.Query,~Reference.rule,size,query,w)) : Nat} =
    (%Equal.sym(Nat,size,Reference.width(query),fit) : @+w: Word(_) ->
       {Words.copies(_,w,boards(_,query)) == Codec.size(Words.read_word(~Reference.Query,~Reference.rule,_,query,w)) : Nat}
     +w => exact_width(query,w,ready))
  observe(word)

def count_raw(+query: Reference.Query,ready: Ready(query)) ->
  {List.length(&2,Word(Reference.width(query)),raw(query)) == Codec.count(Reference.width(query),
    Codec.build(~Catalog.Key,~Catalog.structural,Reference.width(query),Reference.key(query),
      Words.seen(Route.grow(Reference.prefix(query),Words.Root{})))) : Nat}:
  +n = Reference.width(query)
  +items = raw(query)
  +out = boards(n,query)
  +local = Codec.count(n,Codec.build(~Reference.Query,~Reference.rule,n,query,[]))
  +target = Codec.count(n,Codec.build(~Catalog.Key,~Catalog.structural,n,Reference.key(query),Words.seen(Route.grow(Reference.prefix(query),Words.Root{}))))
  Equal.trans(Nat,List.length(&2,Word(n),items),List.length(&2,Word(n),out),target,
    Equal.cong(+List<Word(n)>,Nat,List.length(&2,Word(n)),items,out,Equal.sym(+List<Word(n)>,out,items,Reference.same_items(n,items))),
    Equal.trans(Nat,List.length(&2,Word(n),out),local,target,
      Words.codec_word_population_count_sized(~Reference.Query,~Reference.width,~Reference.rule,~boards,~Ready,~known,n,Words.Root{},query,ready,{==}),
      Reference.same_tree(n,query,[])))

def at_state(+seen: Nat,+bottom: Nat,+suffix: Nat,+playable: Nat,+cap: Nat,
  +done: +List<Word(Nat.add(seen,1n+bottom))>,+upper: Word(seen),state: Residual.State,
  valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool},
  exact: {Native.reached(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap),
    Live.prefix_bits(Nat.add(seen,1n+bottom),seen,done,upper)) == state : Residual.State},
  length: Encoded.LengthAt(seen,bottom,suffix,Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap),upper,state)) ->
  Laws.CountAt(seen,bottom,suffix,Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap),
    Live.prefix_bits(Nat.add(seen,1n+bottom),seen,done,upper),state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +q : Reference.Query = Reference.Query{seen,bottom,suffix,playable,cap,done,upper,Residual.Live{common,occupied,current,left,residue}}
      +n = Reference.width(q)
      +rows = Nat.add(seen,1n+bottom)
      +key = Reference.key(q)
      +radix = Native.select(Native.catalog_remainder(key))
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +target = Codec.count(n,Codec.build(~Catalog.Key,~Catalog.structural,n,key,Words.seen(Route.grow(Reference.prefix(q),Words.Root{}))))
      disabled =>
        Equal.trans(Nat,History.size(suffix,NativeFree.histories(rows,suffix,radix,factors)),List.length(&2,Word(n),raw(q)),target,
          length,count_raw(q,(valid,(exact,disabled))))

def Laws.codec_free_catalog_count(seen,bottom,suffix,playable,cap,done,upper,valid):
  +rows = Nat.add(seen,1n+bottom)
  +key = Live.key(rows,suffix,done,playable,cap)
  +state = Native.reached(key,Live.prefix_bits(rows,seen,done,upper))
  at_state(seen,bottom,suffix,playable,cap,done,upper,state,valid,{==},
    Encoded.codec_free_live_stripped_length(seen,bottom,suffix,playable,cap,done,upper,valid))

def compose_at(~D: Data,~add: D -> D -> D,~scale: Nat -> D -> D,~free_scale: Nat -> D -> D,~is_zero: D -> Bool,~lift: Nat -> D,
  ~mass: D -> Nat,+seen: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+prefix: +List<Bool>,state: Residual.State,
  native: NativeFree.CountAt(~D,~add,~scale,~free_scale,~is_zero,~lift,~mass,Nat.add(seen,1n+bottom),bottom,suffix,key,state),
  catalog: Laws.CountAt(seen,bottom,suffix,key,prefix,state)) ->
  Laws.NativeAt(~D,~add,~scale,~free_scale,~is_zero,~lift,~mass,seen,bottom,suffix,key,prefix,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +rows = Nat.add(seen,1n+bottom)
      +remaining = Call.remaining(rows,bottom,suffix)
      +saved = Words.seen(Route.grow(prefix,Words.Root{}))
      +radix = Native.select(Native.catalog_remainder(key))
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +count = History.size(suffix,NativeFree.histories(rows,suffix,radix,factors))
      +state : Residual.State = Residual.Live{common,occupied,current,left,residue}
      +actual = mass(Sweep.count_with(~D,~add,~scale,~free_scale,~is_zero,~lift,Residual.rules(key),remaining,state))
      +target = Codec.count(remaining,Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved))
      +disabled => Equal.trans(Nat,actual,count,target,native(disabled),catalog(disabled))

def Laws.codec_row_sweep_native_untracked_catalog_count(D,add,scale,free_scale,is_zero,lift,mass,sum,scaled,lift_ok,seen,bottom,suffix,playable,cap,done,upper,valid):
  +rows = Nat.add(seen,1n+bottom)
  +key = Live.key(rows,suffix,done,playable,cap)
  +prefix = Live.prefix_bits(rows,seen,done,upper)
  compose_at(~D,~add,~scale,~free_scale,~is_zero,~lift,~mass,seen,bottom,suffix,key,prefix,Native.reached(key,prefix),
    NativeFree.codec_row_sweep_untracked_history_count(~D,~add,~scale,~free_scale,~is_zero,~lift,~mass,~sum,~scaled,~lift_ok,
      seen,bottom,suffix,playable,cap,done,upper),
    Laws.codec_free_catalog_count(seen,bottom,suffix,playable,cap,done,upper,valid))

def Laws.codec_row_sweep_scalar_untracked_catalog_count(seen,bottom,suffix,playable,cap,done,upper,valid):
  +rows = Nat.add(seen,1n+bottom)
  +key = Live.key(rows,suffix,done,playable,cap)
  +prefix = Live.prefix_bits(rows,seen,done,upper)
  compose_at(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar_scale,~Sweep.scalar_zero,~Sweep.scalar,~Sweep.scalar,
    seen,bottom,suffix,key,prefix,Native.reached(key,prefix),
    NativeFree.codec_row_sweep_untracked_scalar_histories(seen,bottom,suffix,playable,cap,done,upper),
    Laws.codec_free_catalog_count(seen,bottom,suffix,playable,cap,done,upper,valid))
