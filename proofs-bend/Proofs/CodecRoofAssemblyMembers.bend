import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/Cells.bend as Cells
import ./Arithmetic.bend as A
import ./CodecQuery.bend as Query
import ./CodecRoofAssemblies.bend as AssemblyProof
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofPhysicalRowLaws.bend as Row
import ./CodecWide.bend as Wide
import ./CodecConvolution.bend as Conv
import ./CodecFactorOrder.bend as Factor
import ./CodecRoofAssemblyMembersLaws.bend as Laws

def added(+target: Assembly.Layout,+a: +List<Assembly.Layout>,+b: +List<Assembly.Layout>) ->
  {Laws.multiplicity(target,List.append(&2,Assembly.Layout,a,b)) ==
    Nat.add(Laws.multiplicity(target,a),Laws.multiplicity(target,b)) : Nat}:
  match a:
    case Nil{}: {==}
    case Con{+head,+rest}:
      +hit = Board.size(Laws.same(target,head))
      +tail = Laws.multiplicity(target,rest)
      +extra = Laws.multiplicity(target,b)
      +joined = Laws.multiplicity(target,List.append(&2,Assembly.Layout,rest,b))
      Equal.trans(Nat,Nat.add(hit,joined),Nat.add(hit,Nat.add(tail,extra)),Nat.add(Nat.add(hit,tail),extra),
        Equal.cong(Nat,Nat,n => Nat.add(hit,n),joined,Nat.add(tail,extra),added(target,rest,b)),
        Equal.sym(Nat,Nat.add(Nat.add(hit,tail),extra),Nat.add(hit,Nat.add(tail,extra)),A.add_assoc(hit,tail,extra)))

def weighted(hit: Bool,+a: Bool,+tail: Nat) ->
  {Nat.add(Board.size(Bool.and(hit,a)),Nat.mul(Board.size(hit),tail)) ==
    Nat.mul(Board.size(hit),Nat.add(Board.size(a),tail)) : Nat}:
  match hit:
    case False{}: {==}
    case True{}: Equal.trans(Nat,Nat.add(Board.size(a),Nat.add(tail,0n)),Nat.add(Board.size(a),tail),
      Nat.add(Nat.add(Board.size(a),tail),0n),
      Equal.cong(Nat,Nat,n => Nat.add(Board.size(a),n),Nat.add(tail,0n),tail,A.add_zero(tail)),
      Equal.sym(Nat,Nat.add(Nat.add(Board.size(a),tail),0n),Nat.add(Board.size(a),tail),A.add_zero(Nat.add(Board.size(a),tail))))

def zero_copies(hit: Bool) -> {0n == Nat.mul(Board.size(hit),0n) : Nat}:
  match hit:
    case False{}: {==}
    case True{}: {==}

def attached(+word: +List<Bool>,+prior: Assembly.Layout,+row: +List<Bool>,+before: +List<Assembly.Layout>) ->
  {Laws.multiplicity(Assembly.RowLayout{word,prior},Assembly.attach(row,before)) ==
    Nat.mul(Board.size(Assembly.same_word(word,row)),Laws.multiplicity(prior,before)) : Nat}:
  match before:
    case Nil{}: zero_copies(Assembly.same_word(word,row))
    case Con{+head,+rest}:
      +target : Assembly.Layout = Assembly.RowLayout{word,prior}
      +fits = Assembly.same_word(word,row)
      +ours = Laws.same(prior,head)
      +value = Laws.multiplicity(prior,rest)
      +hit = Board.size(Bool.and(fits,ours))
      +tail = Laws.multiplicity(target,Assembly.attach(row,rest))
      +scaled = Nat.mul(Board.size(fits),value)
      Equal.trans(Nat,Nat.add(hit,tail),Nat.add(hit,scaled),Nat.mul(Board.size(fits),Nat.add(Board.size(ours),value)),
        Equal.cong(Nat,Nat,n => Nat.add(hit,n),tail,scaled,attached(word,prior,row,rest)),weighted(fits,ours,value))

def extended(+word: +List<Bool>,+prior: Assembly.Layout,+options: Assembly.BitRows(),+before: +List<Assembly.Layout>) ->
  {Laws.multiplicity(Assembly.RowLayout{word,prior},Assembly.extend(options,before)) ==
    Nat.mul(Assembly.copies(word,options),Laws.multiplicity(prior,before)) : Nat}:
  match options:
    case Nil{}: {==}
    case Con{+row,+rest}:
      +target : Assembly.Layout = Assembly.RowLayout{word,prior}
      +a = Assembly.attach(row,before)
      +b = Assembly.extend(rest,before)
      +left = Laws.multiplicity(target,a)
      +right = Laws.multiplicity(target,b)
      +copies = Laws.multiplicity(prior,before)
      +head = Board.size(Assembly.same_word(word,row))
      +tail = Assembly.copies(word,rest)
      +sum = Nat.add(Nat.mul(head,copies),Nat.mul(tail,copies))
      Equal.trans(Nat,Laws.multiplicity(target,List.append(&2,Assembly.Layout,a,b)),Nat.add(left,right),Nat.mul(Nat.add(head,tail),copies),
        added(target,a,b),Equal.trans(Nat,Nat.add(left,right),sum,Nat.mul(Nat.add(head,tail),copies),
          Query.sum_exact(left,right,Nat.mul(head,copies),Nat.mul(tail,copies),attached(word,prior,row,before),extended(word,prior,rest,before)),
          Equal.sym(Nat,Nat.mul(Nat.add(head,tail),copies),sum,Wide.mul_left_sum(head,tail,copies))))

def paired(yes: Bool,+word: +List<Bool>,+prior: Assembly.Layout,+rows: Assembly.BitRows(),+before: +List<Assembly.Layout>) ->
  {Laws.multiplicity(Assembly.RowLayout{word,prior},Assembly.pair_if(yes,rows,before)) ==
    Nat.mul(Bool.pick(Nat,yes,Assembly.copies(word,rows),0n),Laws.multiplicity(prior,before)) : Nat}:
  match yes:
    case False{}: {==}
    case True{}: extended(word,prior,rows,before)

def finished(+word: +List<Bool>,+prior: Assembly.Layout,+wanted: Nat,+index: Nat,
  +before: +List<Assembly.Layout>,+groups: +List<Assembly.Group>) ->
  {Laws.multiplicity(Assembly.RowLayout{word,prior},Assembly.finish_row(wanted,index,before,groups)) ==
    Nat.mul(Laws.row_hits(word,wanted,index,groups),Laws.multiplicity(prior,before)) : Nat}:
  match groups:
    case Nil{}: {==}
    case Con{Assembly.Group{+cells,+rows},+rest}:
      +target : Assembly.Layout = Assembly.RowLayout{word,prior}
      +yes = Nat.is_eq(Nat.add(index,cells),wanted)
      +a = Assembly.pair_if(yes,rows,before)
      +b = Assembly.finish_row(wanted,index,before,rest)
      +left = Laws.multiplicity(target,a)
      +right = Laws.multiplicity(target,b)
      +copies = Laws.multiplicity(prior,before)
      +head = Bool.pick(Nat,yes,Assembly.copies(word,rows),0n)
      +tail = Laws.row_hits(word,wanted,index,rest)
      +sum = Nat.add(Nat.mul(head,copies),Nat.mul(tail,copies))
      Equal.trans(Nat,Laws.multiplicity(target,List.append(&2,Assembly.Layout,a,b)),Nat.add(left,right),Nat.mul(Nat.add(head,tail),copies),
        added(target,a,b),Equal.trans(Nat,Nat.add(left,right),sum,Nat.mul(Nat.add(head,tail),copies),
          Query.sum_exact(left,right,Nat.mul(head,copies),Nat.mul(tail,copies),paired(yes,word,prior,rows,before),
            finished(word,prior,wanted,index,before,rest)),
          Equal.sym(Nat,Nat.mul(Nat.add(head,tail),copies),sum,Wide.mul_left_sum(head,tail,copies))))

def Laws.codec_roof_assembly_layer_multiplicity(word,prior,wanted,left,index,before,groups):
  match left:
    case 0n: {==}
    case 1n++k:
      +target : Assembly.Layout = Assembly.RowLayout{word,prior}
      +incoming = Assembly.bucket(before,index)
      +a = Assembly.finish_row(wanted,index,incoming,groups)
      +b = Assembly.combine(wanted,k,1n+index,before,groups)
      +left_count = Laws.multiplicity(target,a)
      +right_count = Laws.multiplicity(target,b)
      +head = Nat.mul(Laws.row_hits(word,wanted,index,groups),Laws.multiplicity(prior,incoming))
      +tail = Laws.predecessors(word,prior,wanted,k,1n+index,before,groups)
      Equal.trans(Nat,Laws.multiplicity(target,List.append(&2,Assembly.Layout,a,b)),Nat.add(left_count,right_count),Nat.add(head,tail),
        added(target,a,b),Query.sum_exact(left_count,right_count,head,tail,finished(word,prior,wanted,index,incoming,groups),
          Laws.codec_roof_assembly_layer_multiplicity(word,prior,wanted,k,1n+index,before,groups)))

def selected_exact(legal: Bool,+accepted: Bool,+word: +List<Bool>,+rows: Assembly.BitRows(),
  checked: {Assembly.copies(word,rows) == Board.size(accepted) : Nat}) ->
  {Assembly.copies(word,Assembly.eligible(legal,rows)) == Laws.selected(accepted,legal) : Nat}:
  match legal accepted:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: checked
    case True{} True{}: checked

def Laws.codec_roof_assembly_group_word_multiplicity(masks,picked,limit,word):
  +n = Row.width(masks)
  +table = Row.table(masks,picked)
  +pos = Assembly.bits(n,word)
  +emitted = Assembly.words(n,table)
  +want = Row.follows(masks,picked,word)
  +have = Board.accepted(n,table,word)
  +pop = Nat.add(Row.forced_count(masks),picked)
  +legal = Bool.and(Nat.is_lt(0n,pop),Nat.is_lt(pop,limit))
  selected_exact(legal,want,pos,emitted,Equal.trans(Nat,Assembly.copies(pos,emitted),Board.size(have),Board.size(want),
    Assembly.codec_roof_assembly_row_word_copies(n,table,word),
    Equal.cong(Bool,Nat,Board.size,have,want,Row.codec_roof_physical_row_language(masks,picked,word))))

def Laws.codec_roof_assembly_population_unique(masks,a,b,word,left,right):
  +physical = Cells.count(Row.width(masks),word)
  +forced = Row.forced_count(masks)
  +at_a = Nat.add(forced,a)
  +at_b = Nat.add(forced,b)
  A.cancel_left(forced,a,b,Equal.trans(Nat,at_a,physical,at_b,
    Equal.sym(Nat,physical,at_a,Row.codec_roof_physical_row_occupancy(masks,a,word,left)),
    Row.codec_roof_physical_row_occupancy(masks,b,word,right)))

def multiplied_zero(+weight: Nat,+count: Nat,zero: {count == 0n : Nat}) ->
  {Nat.mul(weight,count) == 0n : Nat}:
  Equal.trans(Nat,Nat.mul(weight,count),Nat.mul(weight,0n),0n,Equal.cong(Nat,Nat,n => Nat.mul(weight,n),count,0n,zero),
    Conv.mul_zero(weight))

def selected_count(yes: Bool,+a: Nat,+b: Nat,equal: {a == b : Nat}) ->
  {Bool.pick(Nat,yes,a,0n) == Bool.pick(Nat,yes,b,0n) : Nat}:
  match yes:
    case False{}: {==}
    case True{}: equal

def zero_pick(yes: Bool) -> {Bool.pick(Nat,yes,0n,0n) == 0n : Nat}:
  match yes:
    case False{}: {==}
    case True{}: {==}

def one_pick(yes: Bool) -> {Bool.pick(Nat,yes,1n,0n) == Board.size(yes) : Nat}:
  match yes:
    case False{}: {==}
    case True{}: {==}

def row_absent_step(+word: +List<Bool>,+wanted: Nat,+index: Nat,+cells: Nat,+rows: Assembly.BitRows(),+rest: +List<Assembly.Group>,
  proof: Laws.NoRow(word,Con{Assembly.Group{cells,rows},rest}),
  resume: Laws.NoRow(word,rest) -> {Laws.row_hits(word,wanted,index,rest) == 0n : Nat}) ->
  {Laws.row_hits(word,wanted,index,Con{Assembly.Group{cells,rows},rest}) == 0n : Nat}:
  (zero,tail) = proof
  +yes = Nat.is_eq(Nat.add(index,cells),wanted)
  +actual = Assembly.copies(word,rows)
  +more = Laws.row_hits(word,wanted,index,rest)
  +a = Bool.pick(Nat,yes,actual,0n)
  +b = Bool.pick(Nat,yes,0n,0n)
  Query.sum_exact(a,more,0n,0n,
    Equal.trans(Nat,a,b,0n,selected_count(yes,actual,0n,zero),zero_pick(yes)),resume(tail))

def row_absent(+word: +List<Bool>,+wanted: Nat,+index: Nat,+groups: +List<Assembly.Group>,proof: Laws.NoRow(word,groups)) ->
  {Laws.row_hits(word,wanted,index,groups) == 0n : Nat}:
  match groups:
    case Nil{}: {==}
    case Con{Assembly.Group{cells,rows},+rest}:
      row_absent_step(word,wanted,index,cells,rows,rest,proof,tail => row_absent(word,wanted,index,rest,tail))

def no_predecessors_step(+word: +List<Bool>,+prior: Assembly.Layout,+wanted: Nat,+left: Nat,+index: Nat,+before: Assembly.Bins,
  +groups: +List<Assembly.Group>,proof: Laws.NoSource(prior,1n+left,index,before),
  resume: Laws.NoSource(prior,left,1n+index,before) -> {Laws.predecessors(word,prior,wanted,left,1n+index,before,groups) == 0n : Nat}) ->
  {Laws.predecessors(word,prior,wanted,1n+left,index,before,groups) == 0n : Nat}:
  (zero,tail) = proof
  +head = Laws.row_hits(word,wanted,index,groups)
  +n = Laws.multiplicity(prior,Assembly.bucket(before,index))
  +rest = Laws.predecessors(word,prior,wanted,left,1n+index,before,groups)
  Query.sum_exact(Nat.mul(head,n),rest,0n,0n,multiplied_zero(head,n,zero),resume(tail))

def no_predecessors(+word: +List<Bool>,+prior: Assembly.Layout,+wanted: Nat,left: Nat,+index: Nat,+before: Assembly.Bins,
  +groups: +List<Assembly.Group>,proof: Laws.NoSource(prior,left,index,before)) ->
  {Laws.predecessors(word,prior,wanted,left,index,before,groups) == 0n : Nat}:
  match left:
    case 0n: {==}
    case 1n++k: no_predecessors_step(word,prior,wanted,k,index,before,groups,proof,
      tail => no_predecessors(word,prior,wanted,k,1n+index,before,groups,tail))

def no_appended_rows(+word: +List<Bool>,+prior: Assembly.Layout,+wanted: Nat,left: Nat,+index: Nat,+before: Assembly.Bins,
  +groups: +List<Assembly.Group>,+proof: Laws.NoRow(word,groups)) ->
  {Laws.predecessors(word,prior,wanted,left,index,before,groups) == 0n : Nat}:
  match left:
    case 0n: {==}
    case 1n++k:
      +head = Laws.row_hits(word,wanted,index,groups)
      +n = Laws.multiplicity(prior,Assembly.bucket(before,index))
      +rest = Laws.predecessors(word,prior,wanted,k,1n+index,before,groups)
      Query.sum_exact(Nat.mul(head,n),rest,0n,0n,
        Equal.cong(Nat,Nat,m => Nat.mul(m,n),head,0n,row_absent(word,wanted,index,groups,proof)),
        no_appended_rows(word,prior,wanted,k,1n+index,before,groups,proof))

def Laws.codec_roof_assembly_missing_component(word,prior,wanted,left,index,before,groups,missing):
  match missing:
    case Inl{none}:
      Equal.trans(Nat,Laws.multiplicity(Assembly.RowLayout{word,prior},Assembly.combine(wanted,left,index,before,groups)),
        Laws.predecessors(word,prior,wanted,left,index,before,groups),0n,
        Laws.codec_roof_assembly_layer_multiplicity(word,prior,wanted,left,index,before,groups),
        no_predecessors(word,prior,wanted,left,index,before,groups,none))
    case Inr{none}:
      Equal.trans(Nat,Laws.multiplicity(Assembly.RowLayout{word,prior},Assembly.combine(wanted,left,index,before,groups)),
        Laws.predecessors(word,prior,wanted,left,index,before,groups),0n,
        Laws.codec_roof_assembly_layer_multiplicity(word,prior,wanted,left,index,before,groups),
        no_appended_rows(word,prior,wanted,left,index,before,groups,none))

def first_row_once(+word: +List<Bool>,+wanted: Nat,+index: Nat,+cells: Nat,+rows: Assembly.BitRows(),+rest: +List<Assembly.Group>,
  +population: Nat,proof: Laws.OneRow(word,Con{Assembly.Group{cells,rows},rest},0n,population)) ->
  {Laws.row_hits(word,wanted,index,Con{Assembly.Group{cells,rows},rest}) ==
    Board.size(Nat.is_eq(Nat.add(index,population),wanted)) : Nat}:
  (same,(one,clear)) = proof
  +yes = Nat.is_eq(Nat.add(index,cells),wanted)
  +amount = Assembly.copies(word,rows)
  +hit = Bool.pick(Nat,yes,amount,0n)
  +more = Laws.row_hits(word,wanted,index,rest)
  +count = Bool.pick(Nat,yes,1n,0n)
  +target = Board.size(Nat.is_eq(Nat.add(index,population),wanted))
  Equal.trans(Nat,Nat.add(hit,more),Nat.add(count,0n),target,
    Query.sum_exact(hit,more,count,0n,selected_count(yes,amount,1n,one),row_absent(word,wanted,index,rest,clear)),
    Equal.trans(Nat,Nat.add(count,0n),count,target,A.add_zero(count),
      Equal.trans(Nat,count,Board.size(yes),target,one_pick(yes),
        Equal.cong(Nat,Nat,n => Board.size(Nat.is_eq(Nat.add(index,n),wanted)),cells,population,same))))

def later_row_once(+word: +List<Bool>,+wanted: Nat,+index: Nat,+cells: Nat,+rows: Assembly.BitRows(),+rest: +List<Assembly.Group>,
  +offset: Nat,+population: Nat,proof: Laws.OneRow(word,Con{Assembly.Group{cells,rows},rest},1n+offset,population),
  resume: Laws.OneRow(word,rest,offset,population) ->
    {Laws.row_hits(word,wanted,index,rest) == Board.size(Nat.is_eq(Nat.add(index,population),wanted)) : Nat}) ->
  {Laws.row_hits(word,wanted,index,Con{Assembly.Group{cells,rows},rest}) ==
    Board.size(Nat.is_eq(Nat.add(index,population),wanted)) : Nat}:
  (none,tail) = proof
  +yes = Nat.is_eq(Nat.add(index,cells),wanted)
  +amount = Assembly.copies(word,rows)
  +head = Bool.pick(Nat,yes,amount,0n)
  +right = Laws.row_hits(word,wanted,index,rest)
  +target = Board.size(Nat.is_eq(Nat.add(index,population),wanted))
  Query.sum_exact(head,right,0n,target,
    Equal.trans(Nat,head,Bool.pick(Nat,yes,0n,0n),0n,selected_count(yes,amount,0n,none),zero_pick(yes)),resume(tail))

def row_once(+word: +List<Bool>,+wanted: Nat,+index: Nat,+groups: +List<Assembly.Group>,offset: Nat,+population: Nat,
  proof: Laws.OneRow(word,groups,offset,population)) ->
  {Laws.row_hits(word,wanted,index,groups) == Board.size(Nat.is_eq(Nat.add(index,population),wanted)) : Nat}:
  match groups offset:
    case Nil{} _: Empty.absurd({0n == Board.size(Nat.is_eq(Nat.add(index,population),wanted)) : Nat},proof)
    case Con{Assembly.Group{cells,rows},rest} 0n: first_row_once(word,wanted,index,cells,rows,rest,population,proof)
    case Con{Assembly.Group{cells,rows},+rest} 1n++k:
      later_row_once(word,wanted,index,cells,rows,rest,k,population,proof,tail => row_once(word,wanted,index,rest,k,population,tail))

def immediate_source(+word: +List<Bool>,+prior: Assembly.Layout,+wanted: Nat,+left: Nat,+index: Nat,+before: Assembly.Bins,
  +groups: +List<Assembly.Group>,proof: Laws.OneSource(prior,1n+left,index,before,0n)) ->
  {Laws.predecessors(word,prior,wanted,1n+left,index,before,groups) == Laws.row_hits(word,wanted,index,groups) : Nat}:
  (once,none) = proof
  +weight = Laws.row_hits(word,wanted,index,groups)
  +n = Laws.multiplicity(prior,Assembly.bucket(before,index))
  +more = Laws.predecessors(word,prior,wanted,left,1n+index,before,groups)
  Equal.trans(Nat,Nat.add(Nat.mul(weight,n),more),Nat.add(Nat.mul(weight,1n),0n),weight,
    Query.sum_exact(Nat.mul(weight,n),more,Nat.mul(weight,1n),0n,
      Equal.cong(Nat,Nat,c => Nat.mul(weight,c),n,1n,once),no_predecessors(word,prior,wanted,left,1n+index,before,groups,none)),
    Equal.trans(Nat,Nat.add(Nat.mul(weight,1n),0n),Nat.mul(weight,1n),weight,A.add_zero(Nat.mul(weight,1n)),Factor.mul_one(weight)))

def later_source(+word: +List<Bool>,+prior: Assembly.Layout,+wanted: Nat,+left: Nat,+index: Nat,+before: Assembly.Bins,
  +groups: +List<Assembly.Group>,+offset: Nat,proof: Laws.OneSource(prior,1n+left,index,before,1n+offset),
  resume: Laws.OneSource(prior,left,1n+index,before,offset) ->
    {Laws.predecessors(word,prior,wanted,left,1n+index,before,groups) == Laws.row_hits(word,wanted,Laws.location(offset,1n+index),groups) : Nat}) ->
  {Laws.predecessors(word,prior,wanted,1n+left,index,before,groups) == Laws.row_hits(word,wanted,Laws.location(offset,1n+index),groups) : Nat}:
  (zero,tail) = proof
  +head = Laws.row_hits(word,wanted,index,groups)
  +n = Laws.multiplicity(prior,Assembly.bucket(before,index))
  +rest = Laws.predecessors(word,prior,wanted,left,1n+index,before,groups)
  +target = Laws.row_hits(word,wanted,Laws.location(offset,1n+index),groups)
  Query.sum_exact(Nat.mul(head,n),rest,0n,target,multiplied_zero(head,n,zero),resume(tail))

def source_once(+word: +List<Bool>,+prior: Assembly.Layout,+wanted: Nat,left: Nat,+index: Nat,+before: Assembly.Bins,
  +groups: +List<Assembly.Group>,offset: Nat,proof: Laws.OneSource(prior,left,index,before,offset)) ->
  {Laws.predecessors(word,prior,wanted,left,index,before,groups) == Laws.row_hits(word,wanted,Laws.location(offset,index),groups) : Nat}:
  match left offset:
    case 0n j: Empty.absurd({0n == Laws.row_hits(word,wanted,Laws.location(j,index),groups) : Nat},proof)
    case 1n+k 0n: immediate_source(word,prior,wanted,k,index,before,groups,proof)
    case 1n++k 1n++j: later_source(word,prior,wanted,k,index,before,groups,j,proof,
      tail => source_once(word,prior,wanted,k,1n+index,before,groups,j,tail))

def Laws.codec_roof_assembly_unique_extension(word,prior,wanted,left,index,before,groups,source,row,cells,prior_once,row_once_proof):
  +mid = Laws.predecessors(word,prior,wanted,left,index,before,groups)
  +source_index = Laws.location(source,index)
  +count = Laws.row_hits(word,wanted,source_index,groups)
  +target = Board.size(Nat.is_eq(Nat.add(source_index,cells),wanted))
  Equal.trans(Nat,Laws.multiplicity(Assembly.RowLayout{word,prior},Assembly.combine(wanted,left,index,before,groups)),mid,target,
    Laws.codec_roof_assembly_layer_multiplicity(word,prior,wanted,left,index,before,groups),
    Equal.trans(Nat,mid,count,target,source_once(word,prior,wanted,left,index,before,groups,source,prior_once),
      row_once(word,wanted,source_index,groups,row,cells,row_once_proof)))

def survives_increment(choice: Maybe<&2,Nat>,picked: Nat) ->
  {Laws.population_matches(Laws.increment(choice),1n+picked) == Laws.population_matches(choice,picked) : Bool}:
  match choice:
    case None{}: {==}
    case Some{observed}: {==}

def rejects_zero(choice: Maybe<&2,Nat>) -> {False{} == Laws.population_matches(Laws.increment(choice),0n) : Bool}:
  match choice:
    case None{}: {==}
    case Some{_}: {==}

def Laws.codec_roof_assembly_population_from_bits(masks,word,picked):
  match masks word picked:
    case Nil{} WNil{} 0n: {==}
    case Nil{} WNil{} 1n+k: {==}
    case Con{Row.Vacant{},rest} WCon{False{},tail} k: Laws.codec_roof_assembly_population_from_bits(rest,tail,k)
    case Con{Row.Vacant{},rest} WCon{True{},tail} k: {==}
    case Con{Row.Filled{},rest} WCon{True{},tail} k: Laws.codec_roof_assembly_population_from_bits(rest,tail,k)
    case Con{Row.Filled{},rest} WCon{False{},tail} k: {==}
    case Con{Row.Conflict{},rest} WCon{_,_} _: {==}
    case Con{Row.Free{},rest} WCon{False{},tail} 0n: Laws.codec_roof_assembly_population_from_bits(rest,tail,0n)
    case Con{Row.Free{},rest} WCon{False{},tail} 1n+k: Laws.codec_roof_assembly_population_from_bits(rest,tail,1n+k)
    case Con{Row.Free{},rest} WCon{True{},tail} 0n: rejects_zero(Laws.pick_from(rest,tail))
    case Con{Row.Free{},+rest} WCon{True{},+tail} 1n++k:
      +actual = Laws.pick_from(rest,tail)
      +same = survives_increment(actual,k)
      Equal.trans(Bool,Row.follows(rest,k,tail),Laws.population_matches(actual,k),Laws.population_matches(Laws.increment(actual),1n+k),
        Laws.codec_roof_assembly_population_from_bits(rest,tail,k),
        Equal.sym(Bool,Laws.population_matches(Laws.increment(actual),1n+k),Laws.population_matches(actual,k),same))

def more_room(choice: Maybe<&2,Nat>,+free: Nat,prior: Laws.FitsPick(choice,free)) -> Laws.FitsPick(choice,1n+free):
  match choice:
    case None{}: Unit{}
    case Some{picked}: A.le_step(picked,free,prior)

def more_picked(choice: Maybe<&2,Nat>,+free: Nat,prior: Laws.FitsPick(choice,free)) -> Laws.FitsPick(Laws.increment(choice),1n+free):
  match choice:
    case None{}: Unit{}
    case Some{picked}: prior

def Laws.codec_roof_assembly_population_in_range(masks,word):
  match masks word:
    case Nil{} WNil{}: {==}
    case Con{Row.Vacant{},rest} WCon{False{},tail}: Laws.codec_roof_assembly_population_in_range(rest,tail)
    case Con{Row.Vacant{},rest} WCon{True{},tail}: Unit{}
    case Con{Row.Filled{},rest} WCon{True{},tail}: Laws.codec_roof_assembly_population_in_range(rest,tail)
    case Con{Row.Filled{},rest} WCon{False{},tail}: Unit{}
    case Con{Row.Conflict{},rest} WCon{_,_}: Unit{}
    case Con{Row.Free{},+rest} WCon{False{},+tail}:
      more_room(Laws.pick_from(rest,tail),Row.free_count(rest),Laws.codec_roof_assembly_population_in_range(rest,tail))
    case Con{Row.Free{},+rest} WCon{True{},+tail}:
      more_picked(Laws.pick_from(rest,tail),Row.free_count(rest),Laws.codec_roof_assembly_population_in_range(rest,tail))

def location_add(offset: Nat,+index: Nat) -> {Laws.location(offset,index) == Nat.add(offset,index) : Nat}:
  match offset:
    case 0n: {==}
    case 1n++k:
      Equal.trans(Nat,Laws.location(k,1n+index),Nat.add(k,1n+index),1n+Nat.add(k,index),
        location_add(k,1n+index),A.add_succ(k,index))

def location_zero(+offset: Nat) -> {Laws.location(offset,0n) == offset : Nat}:
  Equal.trans(Nat,Laws.location(offset,0n),Nat.add(offset,0n),offset,location_add(offset,0n),A.add_zero(offset))

def tabulated_lookup(+slots: Nat,left: Nat,offset: Nat,+index: Nat,+before: Assembly.Bins,+groups: +List<Assembly.Group>,
  within: {Nat.is_le(1n+offset,left) == True{} : Bool}) ->
  {Assembly.at(offset,Assembly.tabulate(slots,left,index,before,groups)) ==
    Assembly.combine(Laws.location(offset,index),slots,0n,before,groups) : +List<Assembly.Layout>}:
  match left offset:
    case 0n k:
      Empty.absurd({Assembly.at(k,[]) == Assembly.combine(Laws.location(k,index),slots,0n,before,groups) : +List<Assembly.Layout>},A.false_true(within))
    case 1n+k 0n: {==}
    case 1n++k 1n++j: tabulated_lookup(slots,k,j,1n+index,before,groups,within)

def checked_bucket(+slots: Nat,+wanted: Nat,+before: Assembly.Bins,+groups: +List<Assembly.Group>,
  within: {Nat.is_le(1n+wanted,slots) == True{} : Bool}) ->
  {Assembly.bucket(Assembly.Bins{Assembly.tabulate(slots,slots,0n,before,groups)},wanted) ==
    Assembly.combine(wanted,slots,0n,before,groups) : +List<Assembly.Layout>}:
  +a = Assembly.at(wanted,Assembly.tabulate(slots,slots,0n,before,groups))
  +i = Laws.location(wanted,0n)
  Equal.trans(+List<Assembly.Layout>,a,Assembly.combine(i,slots,0n,before,groups),Assembly.combine(wanted,slots,0n,before,groups),
    tabulated_lookup(slots,slots,wanted,0n,before,groups,within),
    Equal.cong(Nat,+List<Assembly.Layout>,n => Assembly.combine(n,slots,0n,before,groups),i,wanted,location_zero(wanted)))

def Laws.codec_roof_assembly_unique_bucket(word,prior,wanted,slots,before,groups,source,row,cells,within,prior_once,row_once_proof):
  +target : Assembly.Layout = Assembly.RowLayout{word,prior}
  +actual = Assembly.bucket(Assembly.Bins{Assembly.tabulate(slots,slots,0n,before,groups)},wanted)
  +expected = Assembly.combine(wanted,slots,0n,before,groups)
  +i = Laws.location(source,0n)
  +old = Board.size(Nat.is_eq(Nat.add(i,cells),wanted))
  +want = Board.size(Nat.is_eq(Nat.add(source,cells),wanted))
  Equal.trans(Nat,Laws.multiplicity(target,actual),Laws.multiplicity(target,expected),want,
    Equal.cong(+List<Assembly.Layout>,Nat,xs => Laws.multiplicity(target,xs),actual,expected,checked_bucket(slots,wanted,before,groups,within)),
    Equal.trans(Nat,Laws.multiplicity(target,expected),old,want,
      Laws.codec_roof_assembly_unique_extension(word,prior,wanted,slots,0n,before,groups,source,row,cells,prior_once,row_once_proof),
      Equal.cong(Nat,Nat,n => Board.size(Nat.is_eq(Nat.add(n,cells),wanted)),i,source,location_zero(source))))

def Laws.codec_roof_assembly_missing_bucket(word,prior,wanted,slots,before,groups,within,missing):
  +target : Assembly.Layout = Assembly.RowLayout{word,prior}
  +actual = Assembly.bucket(Assembly.Bins{Assembly.tabulate(slots,slots,0n,before,groups)},wanted)
  +expected = Assembly.combine(wanted,slots,0n,before,groups)
  Equal.trans(Nat,Laws.multiplicity(target,actual),Laws.multiplicity(target,expected),0n,
    Equal.cong(+List<Assembly.Layout>,Nat,xs => Laws.multiplicity(target,xs),actual,expected,checked_bucket(slots,wanted,before,groups,within)),
    Laws.codec_roof_assembly_missing_component(word,prior,wanted,slots,0n,before,groups,missing))
