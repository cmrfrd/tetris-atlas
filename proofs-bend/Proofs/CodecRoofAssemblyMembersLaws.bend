import Base
import ../Tetris/BoardCodec.bend as Board
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofPhysicalRowLaws.bend as Row

# 196. Multiplicity of physical rows and assembled layouts

def same(a: Assembly.Layout,b: Assembly.Layout) -> Bool:
  match a b:
    case Assembly.Ground{} Assembly.Ground{}: True{}
    case Assembly.RowLayout{word,older} Assembly.RowLayout{other,rest}:
      Bool.and(Assembly.same_word(word,other),same(older,rest))
    case _ _: False{}

def multiplicity(+target: Assembly.Layout,layouts: +List<Assembly.Layout>) -> Nat:
  match layouts:
    case Nil{}: 0n
    case Con{layout,rest}: Nat.add(Board.size(same(target,layout)),multiplicity(target,rest))

def row_hits(+word: +List<Bool>,+wanted: Nat,+prior_cells: Nat,groups: +List<Assembly.Group>) -> Nat:
  match groups:
    case Nil{}: 0n
    case Con{Assembly.Group{cells,rows},rest}:
      Nat.add(Bool.pick(Nat,Nat.is_eq(Nat.add(prior_cells,cells),wanted),Assembly.copies(word,rows),0n),
        row_hits(word,wanted,prior_cells,rest))

def predecessors(+word: +List<Bool>,+prior: Assembly.Layout,+wanted: Nat,left: Nat,+index: Nat,
  +before: Assembly.Bins,+groups: +List<Assembly.Group>) -> Nat:
  match left:
    case 0n: 0n
    case 1n+k:
      Nat.add(Nat.mul(row_hits(word,wanted,index,groups),multiplicity(prior,Assembly.bucket(before,index))),
        predecessors(word,prior,wanted,k,1n+index,before,groups))

# Guarantees: the occurrences of a given appended layout in one convolution step are the sum of its row-word occurrences times its predecessor occurrences.
# Why it matters: there is no multiplicity from another row word or another predecessor layout.
law codec_roof_assembly_layer_multiplicity:
  for +word: +List<Bool>
  for +prior: Assembly.Layout
  for +wanted: Nat
  for +left: Nat
  for +index: Nat
  for +before: Assembly.Bins
  for +groups: +List<Assembly.Group>
  {multiplicity(Assembly.RowLayout{word,prior},Assembly.combine(wanted,left,index,before,groups)) ==
    predecessors(word,prior,wanted,left,index,before,groups) : Nat}

def selected(accepted: Bool,proper: Bool) -> Nat:
  Board.size(Bool.and(accepted,proper))

def from_group(+word: +List<Bool>,group: Assembly.Group) -> Nat:
  Assembly.Group{_,rows} = group
  Assembly.copies(word,rows)

# Guarantees: within a population group a physical row occurs exactly once if it obeys the masks, has that free-cell population, and is neither empty nor full.
# Why it matters: the occurrences used by the layered law are determined by the physical row's bits.
law codec_roof_assembly_group_word_multiplicity:
  for +masks: +List<Row.Cell>
  for +picked: Nat
  for +limit: Nat
  for +word: Word(Row.width(masks))
  {from_group(Assembly.bits(Row.width(masks),word),Assembly.group(limit,masks,picked)) ==
    selected(Row.follows(masks,picked,word),
      Bool.and(Nat.is_lt(0n,Nat.add(Row.forced_count(masks),picked)),Nat.is_lt(Nat.add(Row.forced_count(masks),picked),limit))) : Nat}

# Guarantees: a physical row that obeys the masks cannot appear in two different free-cell populations.
# Why it matters: splitting the row options by population cannot create an alias of a legal row.
law codec_roof_assembly_population_unique:
  for +masks: +List<Row.Cell>
  for +a: Nat
  for +b: Nat
  for +word: Word(Row.width(masks))
  for left: {Row.follows(masks,a,word) == True{} : Bool}
  for right: {Row.follows(masks,b,word) == True{} : Bool}
  {a == b : Nat}

def location(offset: Nat,+index: Nat) -> Nat:
  match offset:
    case 0n: index
    case 1n+k: location(k,1n+index)

def NoSource(+prior: Assembly.Layout,left: Nat,+index: Nat,+before: Assembly.Bins) -> Data:
  match left:
    case 0n: Unit
    case 1n+k: Sigma<&2,&2,{multiplicity(prior,Assembly.bucket(before,index)) == 0n : Nat},_ =>
      NoSource(prior,k,1n+index,before)>

def OneSource(+prior: Assembly.Layout,left: Nat,+index: Nat,+before: Assembly.Bins,offset: Nat) -> Data:
  match left offset:
    case 0n _: Empty
    case 1n+k 0n: Sigma<&2,&2,{multiplicity(prior,Assembly.bucket(before,index)) == 1n : Nat},_ =>
      NoSource(prior,k,1n+index,before)>
    case 1n+k 1n+j: Sigma<&2,&2,{multiplicity(prior,Assembly.bucket(before,index)) == 0n : Nat},_ =>
      OneSource(prior,k,1n+index,before,j)>

def NoRow(+word: +List<Bool>,groups: +List<Assembly.Group>) -> Data:
  match groups:
    case Nil{}: Unit
    case Con{Assembly.Group{_,rows},rest}: Sigma<&2,&2,{Assembly.copies(word,rows) == 0n : Nat},_ => NoRow(word,rest)>

def OneRow(+word: +List<Bool>,groups: +List<Assembly.Group>,offset: Nat,+population: Nat) -> Data:
  match groups offset:
    case Nil{} _: Empty
    case Con{Assembly.Group{cells,rows},rest} 0n:
      Sigma<&2,&2,{cells == population : Nat},_ => Sigma<&2,&2,{Assembly.copies(word,rows) == 1n : Nat},_ => NoRow(word,rest)>>
    case Con{Assembly.Group{_,rows},rest} 1n+k:
      Sigma<&2,&2,{Assembly.copies(word,rows) == 0n : Nat},_ => OneRow(word,rest,k,population)>

# Guarantees: if either component is absent from every scanned option, the combined layout is absent at every destination.
# Why it matters: a valid prefix layout cannot be produced by substituting a different predecessor or row.
law codec_roof_assembly_missing_component:
  for +word: +List<Bool>
  for +prior: Assembly.Layout
  for +wanted: Nat
  for +left: Nat
  for +index: Nat
  for +before: Assembly.Bins
  for +groups: +List<Assembly.Group>
  for missing: Either<&2,&2,NoSource(prior,left,index,before),NoRow(word,groups)>
  {multiplicity(Assembly.RowLayout{word,prior},Assembly.combine(wanted,left,index,before,groups)) == 0n : Nat}

# Guarantees: a unique predecessor and unique row group produce one copy at their combined occupied-cell total and zero copies at every other total.
# Why it matters: this is the transition invariant needed to propagate exact membership and uniqueness across the lower sweep.
law codec_roof_assembly_unique_extension:
  for +word: +List<Bool>
  for +prior: Assembly.Layout
  for +wanted: Nat
  for +left: Nat
  for +index: Nat
  for +before: Assembly.Bins
  for +groups: +List<Assembly.Group>
  for +source: Nat
  for +row: Nat
  for +cells: Nat
  for prior_once: OneSource(prior,left,index,before,source)
  for row_once: OneRow(word,groups,row,cells)
  {multiplicity(Assembly.RowLayout{word,prior},Assembly.combine(wanted,left,index,before,groups)) ==
    Board.size(Nat.is_eq(Nat.add(location(source,index),cells),wanted)) : Nat}

def increment(choice: Maybe<&2,Nat>) -> Maybe<&2,Nat>:
  match choice:
    case None{}: None{}
    case Some{picked}: Some{1n+picked}

def pick_from(+masks: +List<Row.Cell>,word: Word(Row.width(masks))) -> Maybe<&2,Nat>:
  match masks word:
    case Nil{} WNil{}: Some{0n}
    case Con{Row.Vacant{},rest} WCon{False{},tail}: pick_from(rest,tail)
    case Con{Row.Filled{},rest} WCon{True{},tail}: pick_from(rest,tail)
    case Con{Row.Free{},rest} WCon{False{},tail}: pick_from(rest,tail)
    case Con{Row.Free{},rest} WCon{True{},tail}: increment(pick_from(rest,tail))
    case _ _: None{}

def population_matches(choice: Maybe<&2,Nat>,picked: Nat) -> Bool:
  match choice:
    case None{}: False{}
    case Some{observed}: Nat.is_eq(observed,picked)

def FitsPick(choice: Maybe<&2,Nat>,free: Nat) -> Data:
  match choice:
    case None{}: Unit
    case Some{picked}: {Nat.is_le(picked,free) == True{} : Bool}

# Guarantees: direct inspection of a row's positioned bits determines both whether the masks allow it and the only possible free-cell population.
# Why it matters: the complete assembly can be checked from its bits without replaying how it was generated.
law codec_roof_assembly_population_from_bits:
  for +masks: +List<Row.Cell>
  for +word: Word(Row.width(masks))
  for +picked: Nat
  {Row.follows(masks,picked,word) == population_matches(pick_from(masks,word),picked) : Bool}

# Guarantees: an admissible row's inspected population is within the range of options emitted by the row generator.
# Why it matters: exact membership needs both uniqueness and coverage of the matching population.
law codec_roof_assembly_population_in_range:
  for +masks: +List<Row.Cell>
  for +word: Word(Row.width(masks))
  FitsPick(pick_from(masks,word),Row.free_count(masks))

# Guarantees: in the actual next bucket table, a unique extendable predecessor and its unique eligible row appear exactly once at their combined total.
# Why it matters: the proof applies to the table threaded through the sweep, independently of the list construction order inside each bucket.
law codec_roof_assembly_unique_bucket:
  for +word: +List<Bool>
  for +prior: Assembly.Layout
  for +wanted: Nat
  for +slots: Nat
  for +before: Assembly.Bins
  for +groups: +List<Assembly.Group>
  for +source: Nat
  for +row: Nat
  for +cells: Nat
  for within: {Nat.is_le(1n+wanted,slots) == True{} : Bool}
  for prior_once: OneSource(prior,slots,0n,before,source)
  for row_once: OneRow(word,groups,row,cells)
  {multiplicity(Assembly.RowLayout{word,prior},Assembly.bucket(Assembly.Bins{Assembly.tabulate(slots,slots,0n,before,groups)},wanted)) ==
    Board.size(Nat.is_eq(Nat.add(source,cells),wanted)) : Nat}

# Guarantees: the next bucket has no occurrence when either the predecessor layout or its proposed row is missing.
# Why it matters: the actual table cannot produce a layout with a disallowed component.
law codec_roof_assembly_missing_bucket:
  for +word: +List<Bool>
  for +prior: Assembly.Layout
  for +wanted: Nat
  for +slots: Nat
  for +before: Assembly.Bins
  for +groups: +List<Assembly.Group>
  for within: {Nat.is_le(1n+wanted,slots) == True{} : Bool}
  for missing: Either<&2,&2,NoSource(prior,slots,0n,before),NoRow(word,groups)>
  {multiplicity(Assembly.RowLayout{word,prior},Assembly.bucket(Assembly.Bins{Assembly.tabulate(slots,slots,0n,before,groups)},wanted)) == 0n : Nat}
