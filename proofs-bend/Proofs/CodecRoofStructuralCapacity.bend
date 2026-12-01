import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoof.bend as Roof
import ./Arithmetic.bend as A
import ./CodecDifference.bend as DifferenceProof
import ./CodecDifferenceLaws.bend as Difference
import ./CodecRoofCanonicalGate.bend as Gate
import ./CodecRoofCanonicalPopulationLaws.bend as Canonical
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofGridPopulationLaws.bend as Population
import ./CodecRoofPlayableGridLaws.bend as Playable
import ./CodecRoofPrefixLaws.bend as Prefix
import ./CodecRoofWordPrefix.bend as PrefixProof
import ./CodecRoofWordPrefixLaws.bend as WordPrefix
import ./CodecRoofWordLaws.bend as WordGrid
import ./CodecWordPopulation.bend as WordsProof
import ./CodecWordPopulationLaws.bend as Words
import ./CodecRoofWordPopulation.bend as Convert
import ./CodecRoofStructuralCapacityLaws.bend as Laws

def pick_filter(+scope: Bool,+base: Bool,+board: Convert.Grid20()) -> Bool:
  Bool.and(Bool.and(scope,base),Bool.and(Laws.tall(board),Laws.roof(board)))

def arranged(height: Bool,scope: Bool,covered: Bool,+base: Bool) ->
  {Bool.and(Bool.and(scope,base),Bool.and(height,covered)) == Gate.eligible(height,scope,covered,base) : Bool}:
  match height scope covered base:
    case False{} False{} _ _: {==}
    case False{} True{} _ False{}: {==}
    case False{} True{} _ True{}: {==}
    case True{} False{} _ _: {==}
    case True{} True{} False{} False{}: {==}
    case True{} True{} False{} True{}: {==}
    case True{} True{} True{} False{}: {==}
    case True{} True{} True{} True{}: {==}

def leaf_test(+prefix: +List<Bool>,+cap: Nat,+full: Word(200n)) ->
  {Laws.removed(Laws.Query{prefix,cap},Codec.collect(200n,[],full)) == Canonical.eligible(prefix,cap,WordGrid.decode(10n,full)) : Bool}:
  +raw = Codec.collect(200n,[],full)
  +board = WordGrid.decode(10n,full)
  +current = Laws.word(raw)
  +base = Catalog.structural(Laws.key(cap),raw)
  +native = Grid.native_columns(10n,20n,board)
  +known = Catalog.accepts_stats(10n,cap,Catalog.measure(native))
  +observed = Prefix.observed(10n,prefix,native)
  +visit = WordPrefix.observe(200n,full,prefix)
  +same_board = Equal.cong(Word(200n),Bool,value => pick_filter(WordPrefix.observe(200n,value,prefix),base,WordGrid.decode(10n,value)),
     current,full,WordGrid.codec_roof_word_from_collected(200n,full))
  +same_base = Equal.cong(Catalog.BoardStats,Bool,value => Catalog.accepts_stats(10n,cap,value),
    Catalog.measure(Catalog.columns(10n,20n,raw)),Catalog.measure(native),WordGrid.codec_roof_word_catalog_stats(full))
  +goal = Canonical.eligible(prefix,cap,board)
  Equal.trans(Bool,Laws.removed(Laws.Query{prefix,cap},raw),pick_filter(visit,base,board),goal,same_board,
    Equal.trans(Bool,pick_filter(visit,base,board),pick_filter(visit,known,board),goal,
      Equal.cong(Bool,Bool,legal => pick_filter(visit,legal,board),base,known,same_base),
      Equal.trans(Bool,pick_filter(visit,known,board),pick_filter(observed,known,board),goal,
        Equal.cong(Bool,Bool,scope => pick_filter(scope,known,board),visit,observed,
          Equal.sym(Bool,observed,visit,WordPrefix.codec_roof_grid_word_prefix(10n,full,prefix))),
        arranged(Laws.tall(board),observed,Laws.roof(board),known))))

def boards(+n: Nat,+query: Laws.Query) -> +List<Word(n)>:
  Convert.map_grid(n,Laws.grids(query))

def covered_full(query: Laws.Query,+full: Word(200n)) ->
  {Words.copies(200n,full,boards(200n,query)) == Codec.size(Laws.removed(query,Codec.collect(200n,[],full))) : Nat}:
  match query:
    case Laws.Query{+prefix,+cap}:
      +q : Laws.Query = Laws.Query{prefix,cap}
      +view = WordGrid.decode(10n,full)
      +from = Population.copies(12n,10n,view,Laws.grids(q))
      +want = Canonical.eligible(prefix,cap,view)
      +observed = Laws.removed(q,Codec.collect(200n,[],full))
      Equal.trans(Nat,Words.copies(200n,full,boards(200n,q)),from,Codec.size(observed),Convert.mapped_copies(full,Laws.grids(q)),
        Equal.trans(Nat,from,Codec.size(want),Codec.size(observed),Canonical.codec_roof_canonical_grid_occurrences(prefix,cap,view),
          Equal.cong(Bool,Nat,Codec.size,want,observed,Equal.sym(Bool,observed,want,leaf_test(prefix,cap,full)))))

def covered_at(+n: Nat,+query: Laws.Query,eq: {n == 200n : Nat}) ->
  @+full: Word(n) -> {Words.copies(n,full,boards(n,query)) == Codec.size(Laws.removed(query,Codec.collect(n,[],full))) : Nat}:
  %Equal.sym(Nat,n,200n,eq) : @+full: Word(_) ->
    {Words.copies(_,full,boards(_,query)) == Codec.size(Laws.removed(query,Codec.collect(_,[],full))) : Nat}
  full => covered_full(query,full)

def covers(+n: Nat,+query: Laws.Query,+full: Word(n),eq: {n == 200n : Nat}) ->
  {Words.copies(n,full,boards(n,query)) == Codec.size(Laws.removed(query,Codec.collect(n,[],full))) : Nat}:
  covered_at(n,query,eq)(full)

def Laws.codec_roof_structural_prefix_removed_exact(n,query,full):
  +packed = List.length(&2,Word(n),boards(n,query))
  Equal.trans(Nat,Laws.cardinality(query),packed,Laws.removed_mass(n,query),
    Equal.sym(Nat,packed,Laws.cardinality(query),Convert.kept_length(n,Laws.grids(query))),
    Words.codec_word_population_count(~Laws.Query,~200n,~(q => bits => Laws.removed(q,bits)),~boards,~covers,n,Words.Root{},query,full))

def Laws.codec_roof_structural_prefix_partition(n,query,full):
  +count = Laws.cardinality(query)
  +lost = Laws.removed_mass(n,query)
  +kept = Laws.retained_mass(n,query)
  +whole = Laws.structural_capacity(n,query)
  Equal.trans(Nat,whole,Nat.add(lost,kept),Nat.add(count,kept),
    Difference.codec_difference_partition(~Laws.Query,~(q => bits => Laws.admitted(q,bits)),~Laws.excluded,n,query,[]),
    Equal.cong(Nat,Nat,value => Nat.add(value,kept),lost,count,Equal.sym(Nat,count,lost,Laws.codec_roof_structural_prefix_removed_exact(n,query,full))))

def Laws.codec_roof_structural_prefix_bound(n,query,full):
  +count = Laws.cardinality(query)
  +kept = Laws.retained_mass(n,query)
  +whole = Laws.structural_capacity(n,query)
  +parts = Nat.add(count,kept)
  +after = A.le_left(Nat.add(count,0n),count,parts,A.add_zero(count),A.add_left(count,0n,kept,A.zero_le(kept)))
  A.le_right(count,parts,whole,Equal.sym(Nat,whole,parts,Laws.codec_roof_structural_prefix_partition(n,query,full)),after)
