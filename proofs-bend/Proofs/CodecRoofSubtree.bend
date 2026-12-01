import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ./Arithmetic.bend as A
import ./CodecDifference.bend as DifferenceProof
import ./CodecDifferenceLaws.bend as Difference
import ./CodecRoofStructuralCapacity.bend as PopulationProof
import ./CodecRoofStructuralCapacityLaws.bend as Population
import ./CodecRoofWordInterval.bend as IntervalProof
import ./CodecRoofWordIntervalLaws.bend as Interval
import ./CodecRoofWordLaws.bend as WordGrid
import ./CodecRoofWordPopulation.bend as Convert
import ./CodecRoofWordPrefixLaws.bend as Prefix
import ./CodecWordPopulationLaws.bend as Words
import ./CodecRoofWordScope.bend as ScopeProof
import ./CodecRoofWordScopeLaws.bend as Scope
import ./CodecRoofSubtreeLaws.bend as Laws

def guarded(visit: Bool,+legal: Bool,+exclude: Bool,
  positive: {Nat.is_lt(0n,Codec.size(Bool.and(Bool.and(visit,legal),exclude))) == True{} : Bool}) -> {visit == True{} : Bool}:
  match visit:
    case True{}: {==}
    case False{}: Empty.absurd({False{} == True{} : Bool},A.false_true(positive))

def typed_observation(+query: Population.Query,+word: Word(200n)) ->
  {Prefix.observe(200n,Population.word(Codec.collect(200n,[],word)),Laws.requested(query)) ==
    Prefix.observe(200n,word,Laws.requested(query)) : Bool}:
  Equal.cong(Word(200n),Bool,bits => Prefix.observe(200n,bits,Laws.requested(query)),
    Population.word(Codec.collect(200n,[],word)),word,WordGrid.codec_roof_word_from_collected(200n,word))

def positive_prefix(+query: Population.Query,+word: Word(200n),positive: {Nat.is_lt(0n,Words.copies(200n,word,PopulationProof.boards(200n,query))) == True{} : Bool}) ->
  {Prefix.observe(200n,word,Laws.requested(query)) == True{} : Bool}:
  match query:
    case Population.Query{+prefix,+cap}:
      +q : Population.Query = Population.Query{prefix,cap}
      +raw = Codec.collect(200n,[],word)
      +has = Words.copies(200n,word,PopulationProof.boards(200n,q))
      +test = Population.removed(q,raw)
      +visit = Prefix.observe(200n,Population.word(raw),prefix)
      +target = Prefix.observe(200n,word,prefix)
      +true_count = Equal.trans(Bool,Nat.is_lt(0n,Codec.size(test)),Nat.is_lt(0n,has),True{},
        Equal.cong(Nat,Bool,n => Nat.is_lt(0n,n),Codec.size(test),has,
          Equal.sym(Nat,has,Codec.size(test),PopulationProof.covered_full(q,word))),positive)
      Equal.trans(Bool,target,visit,True{},Equal.sym(Bool,visit,target,typed_observation(q,word)),
        guarded(visit,Laws.base(q,raw),Population.excluded(q,raw),true_count))

def support_at(+n: Nat,+query: Population.Query,at: {n == 200n : Nat}) ->
  @+word: Word(n) -> @_: {Nat.is_lt(0n,Words.copies(n,word,PopulationProof.boards(n,query))) == True{} : Bool} ->
    {Prefix.observe(n,word,Laws.requested(query)) == True{} : Bool}:
  %Equal.sym(Nat,n,200n,at) : @+word: Word(_) -> @_: {Nat.is_lt(0n,Words.copies(_,word,PopulationProof.boards(_,query))) == True{} : Bool} ->
      {Prefix.observe(_,word,Laws.requested(query)) == True{} : Bool}
  word => known => positive_prefix(query,word,known)

def support(+n: Nat,+query: Population.Query,+word: Word(n),at: {n == 200n : Nat},
  known: {Nat.is_lt(0n,Words.copies(n,word,PopulationProof.boards(n,query))) == True{} : Bool}) ->
  {Prefix.observe(n,word,Laws.requested(query)) == True{} : Bool}:
  support_at(n,query,at)(word)(known)

def admitted_agrees(+query: Population.Query,+word: Word(200n),seen: {Prefix.observe(200n,word,Laws.requested(query)) == True{} : Bool}) ->
  {Population.admitted(query,Codec.collect(200n,[],word)) == Laws.base(query,Codec.collect(200n,[],word)) : Bool}:
  match query:
    case Population.Query{+prefix,+cap}:
      +q : Population.Query = Population.Query{prefix,cap}
      +raw = Codec.collect(200n,[],word)
      +visit = Prefix.observe(200n,Population.word(raw),prefix)
      +legal = Laws.base(q,raw)
      Equal.cong(Bool,Bool,seen => Bool.and(seen,legal),visit,True{},
        Equal.trans(Bool,visit,Prefix.observe(200n,word,prefix),True{},typed_observation(q,word),seen))

def dropped_agrees(+query: Population.Query,+word: Word(200n),seen: {Prefix.observe(200n,word,Laws.requested(query)) == True{} : Bool}) ->
  {Population.removed(query,Codec.collect(200n,[],word)) == Laws.removed(query,Codec.collect(200n,[],word)) : Bool}:
  +raw = Codec.collect(200n,[],word)
  Equal.cong(Bool,Bool,valid => Bool.and(valid,Population.excluded(query,raw)),
    Population.admitted(query,raw),Laws.base(query,raw),admitted_agrees(query,word,seen))

def agrees_at(+n: Nat,+query: Population.Query,at: {n == 200n : Nat}) ->
  @+word: Word(n) -> @_: {Prefix.observe(n,word,Laws.requested(query)) == True{} : Bool} ->
    {Population.removed(query,Codec.collect(n,[],word)) == Laws.removed(query,Codec.collect(n,[],word)) : Bool}:
  %Equal.sym(Nat,n,200n,at) : @+word: Word(_) -> @_: {Prefix.observe(_,word,Laws.requested(query)) == True{} : Bool} ->
      {Population.removed(query,Codec.collect(_,[],word)) == Laws.removed(query,Codec.collect(_,[],word)) : Bool}
  word => known => dropped_agrees(query,word,known)

def agrees(+n: Nat,+query: Population.Query,+word: Word(n),at: {n == 200n : Nat},
  seen: {Prefix.observe(n,word,Laws.requested(query)) == True{} : Bool}) ->
  {Population.removed(query,Codec.collect(n,[],word)) == Laws.removed(query,Codec.collect(n,[],word)) : Bool}:
  agrees_at(n,query,at)(word)(seen)

def Laws.codec_roof_subtree_removed_exact(left,route,query,at,same):
  +n = Words.full_size(route,left)
  +length = Population.cardinality(query)
  +repacked = List.length(&2,Word(n),PopulationProof.boards(n,query))
  +masked = Codec.count(left,Codec.build(~Population.Query,~(q => bits => Population.removed(q,bits)),left,query,Words.seen(route)))
  +plain = Difference.removed(~Population.Query,~Laws.base,~Population.excluded,left,query,Words.seen(route))
  Equal.trans(Nat,length,repacked,plain,Equal.sym(Nat,repacked,length,Convert.kept_length(n,Population.grids(query))),
    Equal.trans(Nat,repacked,masked,plain,
      Interval.codec_roof_word_interval_count(~Population.Query,~200n,~(q => bits => Population.removed(q,bits)),~PopulationProof.boards,
        ~PopulationProof.covers,left,route,query,at,Scope.codec_roof_population_observes_prefix(~Population.Query,~200n,~PopulationProof.boards,~Laws.requested,~support,route,left,query,at,same)),
      Scope.codec_roof_prefix_rules_count_same(~Population.Query,~200n,~Laws.requested,~(q => bits => Population.removed(q,bits)),~(q => bits => Laws.removed(q,bits)),~agrees,left,route,query,at,same)))

def Laws.codec_roof_subtree_partition(left,route,query,at,same):
  +whole = Laws.structural(left,route,query)
  +loss = Difference.removed(~Population.Query,~Laws.base,~Population.excluded,left,query,Words.seen(route))
  +keep = Laws.retained(left,route,query)
  +physical = Population.cardinality(query)
  Equal.trans(Nat,whole,Nat.add(loss,keep),Nat.add(physical,keep),
    Difference.codec_difference_partition(~Population.Query,~Laws.base,~Population.excluded,left,query,Words.seen(route)),
    Equal.cong(Nat,Nat,k => Nat.add(k,keep),loss,physical,
      Equal.sym(Nat,physical,loss,Laws.codec_roof_subtree_removed_exact(left,route,query,at,same))))
