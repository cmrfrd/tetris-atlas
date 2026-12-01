import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofAssemblyChoicesLaws.bend as Choices
import ./CodecRoofAssemblyMembersLaws.bend as Members
import ./CodecRoofPhysicalRowLaws.bend as Row

# 198. Exact layout occurrences across the full physical sweep

def measure(total: Maybe<&2,Nat>,wanted: Nat) -> Nat:
  match total:
    case None{}: 0n
    case Some{cells}: Board.size(Nat.is_eq(cells,wanted))

def Tracked(+layout: Assembly.Layout,+slots: Nat,+bins: Assembly.Bins,total: Maybe<&2,Nat>) -> Data:
  match total:
    case None{}: Members.NoSource(layout,slots,0n,bins)
    case Some{cells}: Members.OneSource(layout,slots,0n,bins,cells)

def with_row(+forced: Nat,+prior: Nat,picked: Maybe<&2,Nat>) -> Maybe<&2,Nat>:
  match picked:
    case None{}: None{}
    case Some{free}: Some{Nat.add(prior,Nat.add(forced,free))}

def add_row(+forced: Nat,prior: Maybe<&2,Nat>,picked: Maybe<&2,Nat>) -> Maybe<&2,Nat>:
  match prior:
    case None{}: None{}
    case Some{cells}: with_row(forced,cells,picked)

def clip_at(inside: Bool,total: Nat) -> Maybe<&2,Nat>:
  match inside:
    case False{}: None{}
    case True{}: Some{total}

def clip(+slots: Nat,total: Maybe<&2,Nat>) -> Maybe<&2,Nat>:
  match total:
    case None{}: None{}
    case Some{+cells}: clip_at(Nat.is_le(1n+cells,slots),cells)

def next(+slots: Nat,+limit: Nat,+masks: +List<Row.Cell>,prior: Assembly.Bins) -> Assembly.Bins:
  Assembly.Bins{Assembly.tabulate(slots,slots,0n,prior,Assembly.options(limit,masks))}

def appended(+masks: +List<Row.Cell>,word: Word(Row.width(masks)),prior: Assembly.Layout) -> Assembly.Layout:
  Assembly.RowLayout{Assembly.bits(Row.width(masks),word),prior}

def advance_total(+slots: Nat,+limit: Nat,+masks: +List<Row.Cell>,word: Word(Row.width(masks)),mass: Maybe<&2,Nat>) -> Maybe<&2,Nat>:
  clip(slots,add_row(Row.forced_count(masks),mass,Choices.choice(limit,masks,word)))

# Guarantees: the next actual table has one copy at the inspected layout's combined population, or none when a component is invalid or the population exceeds the table.
# Why it matters: the occurrence invariant can be threaded through each physical row.
law codec_roof_assembly_advance_occurrences:
  for +slots: Nat
  for +limit: Nat
  for +masks: +List<Row.Cell>
  for +word: Word(Row.width(masks))
  for +layout: Assembly.Layout
  for +before: Assembly.Bins
  for +mass: Maybe<&2,Nat>
  for accurate: Tracked(layout,slots,before,mass)
  Tracked(appended(masks,word,layout),slots,next(slots,limit,masks,before),advance_total(slots,limit,masks,word,mass))

# Each input word is indexed by the actual mask width of its row.
def Rows(rows: Nat,+fixed: +List<Count.Fixed>) -> Data:
  match rows:
    case 0n: Unit
    case 1n+k: Sigma<&2,&2,Word(Row.width(Row.constraints(k,fixed))),_ => Rows(k,fixed)>

def native_word(+row: Nat,+fixed: +List<Count.Fixed>,columns: +List<U32>) -> Word(Row.width(Row.constraints(row,fixed))):
  match fixed columns:
    case Nil{} _: WNil{}
    case Con{Count.Fixed{_,_},rest} Nil{}: WCon{False{},native_word(row,rest,[])}
    case Con{Count.Fixed{_,_},rest} Con{bits,tail}: WCon{Cells.cell(bits,row),native_word(row,rest,tail)}

def native_rows(rows: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>) -> Rows(rows,fixed):
  match rows:
    case 0n: Unit{}
    case 1n++k: (native_word(k,fixed,columns),native_rows(k,fixed,columns))

type Target is Data:
  Target{layout: Assembly.Layout,total: Maybe<&2,Nat>}

def next_target(+slots: Nat,+limit: Nat,+masks: +List<Row.Cell>,+word: Word(Row.width(masks)),target: Target) -> Target:
  Target{layout,total} = target
  Target{appended(masks,word,layout),advance_total(slots,limit,masks,word,total)}

def fold_target(rows: Nat,+slots: Nat,+limit: Nat,+fixed: +List<Count.Fixed>,words: Rows(rows,fixed),target: Target) -> Target:
  match rows:
    case 0n: target
    case 1n++k:
      (word,rest) = words
      fold_target(k,slots,limit,fixed,rest,next_target(slots,limit,Row.constraints(k,fixed),word,target))

def inspected(+rows: Nat,+slots: Nat,+limit: Nat,+fixed: +List<Count.Fixed>,words: Rows(rows,fixed)) -> Target:
  fold_target(rows,slots,limit,fixed,words,Target{Assembly.Ground{},Some{0n}})

def Occurrences(target: Target,+slots: Nat,+bins: Assembly.Bins) -> Data:
  Target{layout,total} = target
  Tracked(layout,slots,bins,total)

# Guarantees: a complete sequence of positioned row words has exactly the occurrences predicted by physical inspection in the seeded full sweep.
# Why it matters: eligibility and uniqueness follow from the row assignments and their total rather than from counts of assembly paths.
law codec_roof_assembly_sweep_occurrences:
  for +rows: Nat
  for +tail: Nat
  for +limit: Nat
  for +fixed: +List<Count.Fixed>
  for +words: Rows(rows,fixed)
  Occurrences(inspected(rows,1n+tail,limit,fixed,words),1n+tail,Assembly.assemble(rows,limit,1n+tail,fixed,Assembly.Seed{}))

def AtBucket(target: Target,+bins: Assembly.Bins,+wanted: Nat) -> Data:
  Target{layout,total} = target
  {Members.multiplicity(layout,Assembly.bucket(bins,wanted)) == measure(total,wanted) : Nat}

# Guarantees: at every in-range bucket, the seeded full sweep has exactly one copy of the inspected admissible layout at its population and zero otherwise.
# Why it matters: this is the pointwise lower-band membership and uniqueness characterization.
law codec_roof_assembly_sweep_at_bucket:
  for +rows: Nat
  for +tail: Nat
  for +limit: Nat
  for +fixed: +List<Count.Fixed>
  for +words: Rows(rows,fixed)
  for +wanted: Nat
  for within: {Nat.is_le(wanted,tail) == True{} : Bool}
  AtBucket(inspected(rows,1n+tail,limit,fixed,words),Assembly.assemble(rows,limit,1n+tail,fixed,Assembly.Seed{}),wanted)
