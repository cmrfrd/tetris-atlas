import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofAssemblyMembersLaws.bend as Members
import ./CodecRoofPhysicalRowLaws.bend as Row

# 197. Exact choices in the physically enumerated row groups

def keep(proper: Bool,picked: Nat) -> Maybe<&2,Nat>:
  match proper:
    case False{}: None{}
    case True{}: Some{picked}

def permitted(+limit: Nat,+forced: Nat,choice: Maybe<&2,Nat>) -> Maybe<&2,Nat>:
  match choice:
    case None{}: None{}
    case Some{+picked}: keep(Count.allowed(limit,forced,picked),picked)

def choice(+limit: Nat,+masks: +List<Row.Cell>,word: Word(Row.width(masks))) -> Maybe<&2,Nat>:
  permitted(limit,Row.forced_count(masks),Members.pick_from(masks,word))

# Guarantees: an enumerated group contains the row once exactly when its population matches the admissible population inspected from the bits.
# Why it matters: the independent inspection rejects conflicts, empty rows and full rows before any scan of the groups.
law codec_roof_assembly_choice_group:
  for +limit: Nat
  for +masks: +List<Row.Cell>
  for +word: Word(Row.width(masks))
  for +picked: Nat
  {Members.from_group(Assembly.bits(Row.width(masks),word),Assembly.group(limit,masks,picked)) ==
    Board.size(Members.population_matches(choice(limit,masks,word),picked)) : Nat}

def Located(+word: +List<Bool>,+groups: +List<Assembly.Group>,+cells: Nat) -> Data:
  Sigma<&2,&2,Nat,offset => Members.OneRow(word,groups,offset,cells)>

def Classification(+word: +List<Bool>,+groups: +List<Assembly.Group>,+forced: Nat,selected: Maybe<&2,Nat>) -> Data:
  match selected:
    case None{}: Members.NoRow(word,groups)
    case Some{picked}: Located(word,groups,Nat.add(forced,picked))

# Guarantees: across the complete actual group enumeration there are zero copies of an inadmissible row and exactly one copy of an admissible row.
# Why it matters: the next-bucket theorem can use the inspected physical row directly, with both coverage and uniqueness supplied.
law codec_roof_assembly_choice_complete:
  for +limit: Nat
  for +masks: +List<Row.Cell>
  for +word: Word(Row.width(masks))
  Classification(Assembly.bits(Row.width(masks),word),Assembly.options(limit,masks),Row.forced_count(masks),choice(limit,masks,word))

def extension(+prior: Nat,+forced: Nat,selected: Maybe<&2,Nat>,wanted: Nat) -> Nat:
  match selected:
    case None{}: 0n
    case Some{picked}: Board.size(Nat.is_eq(Nat.add(prior,Nat.add(forced,picked)),wanted))

# Guarantees: a unique predecessor extended with a physical row occurs once at the combined population exactly when the row's bits are admissible.
# Why it matters: the actual next table needs no premise about the enumeration of the row choices.
law codec_roof_assembly_classified_bucket:
  for +limit: Nat
  for +masks: +List<Row.Cell>
  for +word: Word(Row.width(masks))
  for +prior: Assembly.Layout
  for +wanted: Nat
  for +slots: Nat
  for +before: Assembly.Bins
  for +source: Nat
  for within: {Nat.is_le(1n+wanted,slots) == True{} : Bool}
  for once: Members.OneSource(prior,slots,0n,before,source)
  {Members.multiplicity(Assembly.RowLayout{Assembly.bits(Row.width(masks),word),prior},
    Assembly.bucket(Assembly.Bins{Assembly.tabulate(slots,slots,0n,before,Assembly.options(limit,masks))},wanted)) ==
    extension(source,Row.forced_count(masks),choice(limit,masks,word),wanted) : Nat}

def SeedOccurrences(layout: Assembly.Layout,+tail: Nat) -> Data:
  match layout:
    case Assembly.Ground{}: Members.OneSource(Assembly.Ground{},1n+tail,0n,Assembly.Seed{},0n)
    case Assembly.RowLayout{word,prior}: Members.NoSource(Assembly.RowLayout{word,prior},1n+tail,0n,Assembly.Seed{})

# Guarantees: the initial table contains the empty layout once at zero, and every nonempty layout is absent.
# Why it matters: the occurrence invariants start from a concrete, exact base state.
law codec_roof_assembly_seed_occurrences:
  for +layout: Assembly.Layout
  for +tail: Nat
  SeedOccurrences(layout,tail)

# Guarantees: the first actual sweep step from the empty layout gives exactly the eligible first rows at their occupied-cell totals.
# Why it matters: even the occurrence premise for the predecessor is supplied directly for the seeded first step.
law codec_roof_assembly_first_bucket:
  for +limit: Nat
  for +masks: +List<Row.Cell>
  for +word: Word(Row.width(masks))
  for +wanted: Nat
  for +tail: Nat
  for within: {Nat.is_le(wanted,tail) == True{} : Bool}
  {Members.multiplicity(Assembly.RowLayout{Assembly.bits(Row.width(masks),word),Assembly.Ground{}},
    Assembly.bucket(Assembly.Bins{Assembly.tabulate(1n+tail,1n+tail,0n,Assembly.Seed{},Assembly.options(limit,masks))},wanted)) ==
    extension(0n,Row.forced_count(masks),choice(limit,masks,word),wanted) : Nat}
