import Base
import ../Tetris/BoardCodec.bend as Codec
import ./CodecQuery.bend as Query
import ./CodecRoofColumnRankLaws.bend as Rank
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofPrefixMass.bend as PrefixMassProof
import ./CodecRoofPrefixMassLaws.bend as PrefixMass
import ./CodecRoofPrefixMassTransport.bend as TransportProof
import ./CodecRoofPrefixMassTransportLaws.bend as Transport
import ./CodecRoofRangeAligned.bend as AlignedProof
import ./CodecRoofRangeAlignedLaws.bend as Aligned
import ./CodecRoofRangeWordMassLaws.bend as Laws
import ./CodecRoofRangeWordOrderLaws.bend as Order
import ./CodecRoofStructuralCapacity.bend as PopulationProof
import ./CodecRoofStructuralCapacityLaws.bend as Population
import ./CodecRoofSubtree.bend as SubtreeProof
import ./CodecRoofSubtreeLaws.bend as Subtree
import ./CodecRoofWord.bend as WordProof
import ./CodecRoofWordIntervalLaws.bend as Interval
import ./CodecRoofWordLaws.bend as WordGrid
import ./CodecRoofWordPopulation.bend as Convert
import ./CodecRoofWordScopeLaws.bend as Scope
import ./CodecWordPopulationLaws.bend as Words

def masked_before(+left: Nat,+route: Words.Route,+cap: Nat,+bound: Word(8n)) -> Nat:
  Rank.before(~Population.Query,~(query => bits => Population.removed(query,bits)),left,8n,Population.Query{Interval.forward(route,[]),cap},Words.seen(route),bound)

def folded(+size: Nat,+column: Nat,+bound: Word(8n),items: +List<Convert.Grid20()>) -> Nat:
  Transport.count(size,Nat.mul(column,20n),bound,Convert.map_grid(size,items))

def packed_test(+column: Nat,+bound: Word(8n),+board: Convert.Grid20()) ->
  {Laws.physical_test(column,bound,board) ==
    Aligned.after(200n,Nat.mul(column,20n),bound,Grid.fit(200n,200n,WordGrid.encode(10n,board))) : Bool}:
  +encoded = WordGrid.encode(10n,board)
  +fitted = Grid.fit(200n,200n,encoded)
  +at = Nat.mul(column,20n)
  +test = Aligned.after(200n,at,bound,encoded)
  +filtered = Laws.physical_test(column,bound,board)
  Equal.trans(Bool,filtered,Order.admits(column,10n,bound,encoded),Aligned.after(200n,at,bound,fitted),
    Order.codec_roof_range_word_order(column,10n,bound,board),
    Equal.trans(Bool,Order.admits(column,10n,bound,encoded),test,Aligned.after(200n,at,bound,fitted),
      Aligned.codec_roof_range_encoded_at(column,10n,bound,encoded),
      Equal.cong(Word(200n),Bool,word => Aligned.after(200n,at,bound,word),encoded,fitted,
        Equal.sym(Word(200n),fitted,encoded,WordProof.fit_same(200n,encoded)))))

def mapped_count(+column: Nat,+bound: Word(8n),items: +List<Convert.Grid20()>) ->
  {Laws.count_layouts(column,bound,items) ==
    folded(200n,column,bound,items) : Nat}:
  match items:
    case Nil{}: {==}
    case Con{+head,+rest}:
      +physical = Laws.physical_test(column,bound,head)
      +ordered = Aligned.after(200n,Nat.mul(column,20n),bound,Grid.fit(200n,200n,WordGrid.encode(10n,head)))
      Query.sum_exact(Codec.size(physical),Laws.count_layouts(column,bound,rest),
        Codec.size(ordered),folded(200n,column,bound,rest),Equal.cong(Bool,Nat,Codec.size,physical,ordered,packed_test(column,bound,head)),
        mapped_count(column,bound,rest))

def packed_at(+size: Nat,+column: Nat,+bound: Word(8n),+items: +List<Convert.Grid20()>,at: {size == 200n : Nat}) ->
  {Laws.count_layouts(column,bound,items) ==
    folded(size,column,bound,items) : Nat}:
  Equal.trans(Nat,Laws.count_layouts(column,bound,items),
    folded(200n,column,bound,items),folded(size,column,bound,items),mapped_count(column,bound,items),
    Equal.cong(Nat,Nat,n => folded(n,column,bound,items),200n,size,Equal.sym(Nat,size,200n,at)))

def offset_agrees(+route: Words.Route,+column: Nat,
  aligned: {Nat.mul(column,20n) == List.length(&2,Bool,Interval.forward(route,[])) : Nat}) ->
  {Nat.mul(column,20n) == Aligned.bits(route,0n) : Nat}:
  +offset = Nat.mul(column,20n)
  +bits = Aligned.bits(route,0n)
  +length = List.length(&2,Bool,Interval.forward(route,[]))
  Equal.trans(Nat,offset,length,bits,aligned,Equal.sym(Nat,bits,length,Aligned.codec_roof_range_route_length(route)))

def packed_query(+size: Nat,+column: Nat,+bound: Word(8n),+query: Population.Query,at: {size == 200n : Nat}) ->
  {Laws.count(column,bound,query) ==
    Transport.count(size,Nat.mul(column,20n),bound,PopulationProof.boards(size,query)) : Nat}:
  packed_at(size,column,bound,Population.grids(query),at)

def packed_skips(+left: Nat,+route: Words.Route,+cap: Nat,+column: Nat,+bound: Word(8n),
  +at: {Words.full_size(route,8n+left) == 200n : Nat},
  aligned: {Nat.mul(column,20n) == List.length(&2,Bool,Interval.forward(route,[])) : Nat}) ->
  {Transport.count(Words.full_size(route,8n+left),Nat.mul(column,20n),bound,
      PopulationProof.boards(Words.full_size(route,8n+left),Population.Query{Interval.forward(route,[]),cap})) ==
    masked_before(left,route,cap,bound) : Nat}:
  +n = Words.full_size(route,8n+left)
  +query : Population.Query = Population.Query{Interval.forward(route,[]),cap}
  +items = PopulationProof.boards(n,query)
  +projected = Words.follow(route,8n+left,items)
  +mask = PrefixMass.before(left,8n,bound,projected)
  Equal.trans(Nat,Transport.count(n,Nat.mul(column,20n),bound,items),mask,masked_before(left,route,cap,bound),
    Transport.codec_roof_prefix_mass_transport(route,left,Nat.mul(column,20n),bound,items,offset_agrees(route,column,aligned),
      Scope.codec_roof_population_observes_prefix(~Population.Query,~200n,~PopulationProof.boards,~Subtree.requested,~SubtreeProof.support,
        route,8n+left,query,at,{==})),
    PrefixMass.codec_roof_prefix_mass_exact(~Population.Query,~200n,~(query => bits => Population.removed(query,bits)),
      ~PopulationProof.boards,~PopulationProof.covers,left,8n,route,query,bound,at))

def masked_mass(+left: Nat,+route: Words.Route,+cap: Nat,+column: Nat,+bound: Word(8n),
  +at: {Words.full_size(route,8n+left) == 200n : Nat},
  aligned: {Nat.mul(column,20n) == List.length(&2,Bool,Interval.forward(route,[])) : Nat}) ->
  {Laws.count(column,bound,Population.Query{Interval.forward(route,[]),cap}) ==
    masked_before(left,route,cap,bound) : Nat}:
  +n = Words.full_size(route,8n+left)
  +query : Population.Query = Population.Query{Interval.forward(route,[]),cap}
  Equal.trans(Nat,Laws.count(column,bound,query),Transport.count(n,Nat.mul(column,20n),bound,PopulationProof.boards(n,query)),
    masked_before(left,route,cap,bound),packed_query(n,column,bound,query,at),packed_skips(left,route,cap,column,bound,at,aligned))

def ordinary_rank(+left: Nat,+route: Words.Route,+cap: Nat,+bound: Word(8n),
  at: {Words.full_size(route,8n+left) == 200n : Nat}) ->
  {masked_before(left,route,cap,bound) == Laws.skipped(left,route,cap,bound) : Nat}:
  +query : Population.Query = Population.Query{Interval.forward(route,[]),cap}
  +start = Words.seen(route)
  +restricted = Codec.build(~Population.Query,~(query => bits => Population.removed(query,bits)),8n+left,query,start)
  +ordinary = Codec.build(~Nat,~(cap => bits => Subtree.removed(cap,bits)),8n+left,cap,start)
  Equal.cong(Codec.Table<8n+left>,Nat,tree => Rank.skipped(left,Rank.read(left,8n,tree,bound)),restricted,ordinary,
    Scope.codec_roof_prefix_rules_tree_same(~Population.Query,~Nat,~Subtree.hole_cap,~200n,~Subtree.requested,
      ~(query => bits => Population.removed(query,bits)),~(cap => bits => Subtree.removed(cap,bits)),~SubtreeProof.agrees,8n+left,route,query,at,{==}))

def Laws.codec_roof_range_word_mass(left,route,cap,column,bound,at,aligned):
  Equal.trans(Nat,Laws.count(column,bound,Population.Query{Interval.forward(route,[]),cap}),
    masked_before(left,route,cap,bound),Laws.skipped(left,route,cap,bound),
    masked_mass(left,route,cap,column,bound,at,aligned),ordinary_rank(left,route,cap,bound,at))
