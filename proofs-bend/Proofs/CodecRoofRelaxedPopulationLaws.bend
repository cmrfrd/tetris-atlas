import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofCorrectionLaws.bend as Correction
import ./CodecRoofForwardModel.bend as Forward
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofMergeLaws.bend as Merge
import ./CodecRoofRecursiveCorrectionLaws.bend as Recursive
import ./CodecRoofTerminalBin.bend as Bin
import ./ParityResidue.bend as Residue
import ./CodecRoofRowPartitionLaws.bend as Row

# 256. Physical population for the relaxed full-height leaf

type Query is Data:
  Query{lower: Polynomial.Polynomial,cap: Nat,border: Frontier.Border}
  Label{bin: Bin.Bin}

def border(query: Query) -> Frontier.Border:
  match query:
    case Query{_,_,wall}: wall
    case Label{bin}: Bin.border(bin)

def weight(query: Query,cursor: Upper.Cursor) -> Nat:
  match query cursor:
    case Query{lower,cap,_} Upper.Cursor{_,_,_,_,holes,cells}: Budget.every(lower,120n,120n,0n,holes,cells,cap,2n)
    case Label{Bin.Bin{_,_,wanted,odd}} Upper.Cursor{_,_,_,_,holes,cells}:
      Bin.indicator(True{},Nat.is_eq(holes,wanted),odd,Residue.bit(cells))

def denied(query: Query,blocked: Bool,holes: Nat) -> Bool:
  match query:
    case Query{_,_,_}: blocked
    case Label{bin}: Bool.or(blocked,Bool.not(Nat.is_le(holes,Bin.cap(bin))))

def blocked(+query: Query,+cursor: Upper.Cursor,+byte: Upper.Byte,shapes: +List<Game.Shape>) -> Bool:
  denied(query,Frontier.possible(Upper.window(cursor,byte),shapes),Nat.add(Forward.holes(cursor),Upper.byte_cost(byte)))

def mass(items: +List<Row.Entry>) -> Nat:
  match items:
    case Nil{}: 0n
    case Con{Row.Entry{_,_,value},tail}: Nat.add(value,mass(tail))

def record(allowed: Bool,layout: +List<U32>,weight: Nat,rest: +List<Row.Entry>) -> +List<Row.Entry>:
  match allowed layout:
    case True{} Con{first,tail}: Con{Row.Entry{first,tail,weight},rest}
    case _ _: rest

def visit(blocked: Bool,rest: +List<Row.Entry>,descend: +List<Row.Entry> -> +List<Row.Entry>) -> +List<Row.Entry>:
  match blocked:
    case True{}: rest
    case False{}: descend(rest)

# The reference list is only used in proofs. Its elements aggregate lower
# layouts by the common upper word, with no filter on upper rows yet.
def enumerate(+stages: +List<Upper.Stage>,options: +List<Upper.Byte>,+cursor: Upper.Cursor,
  +reversed: +List<U32>,+query: Query,rest: +List<Row.Entry>) -> +List<Row.Entry>:
  match stages options:
    case Nil{} _:
      record(Merge.roof_only(cursor,border(query)),List.reverse(&2,U32,reversed),weight(query,cursor),rest)
    case Con{_,_} Nil{}: rest
    case Con{Upper.Stage{+all,+shapes},+tail} Con{Upper.Byte{+bits,+holes,+cells},later}:
      +head : Upper.Byte = Upper.Byte{bits,holes,cells}
      +next : +List<Upper.Stage> = Con{Upper.Stage{all,shapes},tail}
      +remaining = enumerate(next,later,cursor,reversed,query,rest)
      visit(blocked(query,cursor,head,shapes),remaining,
        suffix => enumerate(tail,Upper.head_options(tail),Upper.join(cursor,head),Con{bits,reversed},query,suffix))

def from_stages(+query: Query,+schedule: +List<Upper.Stage>) -> +List<Row.Entry>:
  enumerate(schedule,Upper.head_options(schedule),Upper.initial(),[],query,[])

def prepared(context: Bound.RowQuery,plan: Frontier.Plan) -> +List<Row.Entry>:
  match context plan:
    case Bound.RowQuery{Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},+fixed,_,_} Frontier.Plan{shapes,border}:
      from_stages(Query{Assembly.assembled_model(12n,10n,fixed),cap,border},Upper.stages(Upper.columns(fixed),shapes))
    case _ _: []

def population(+context: Bound.RowQuery) -> +List<Row.Entry>:
  prepared(context,Frontier.compile())

# Guarantees: the row correction's partition holds for the relaxed physical words and their whole-board weights.
# Why it matters: no additional partition hypothesis is needed for this specific reference model.
law codec_roof_relaxed_population_partition:
  Recursive.Partition(~Bound.RowQuery,~Row.model(~Bound.RowQuery,~population))

def full_height(cap: Nat) -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap}

# Guarantees: any exact correction receipt counts the reference population with seven mixed rows if its masked leaf receipts are sound for this query.
# Why it matters: no partition assumption or assurance about unrelated key shapes is required.
law codec_roof_corrected_relaxed_population:
  for ~quota: Nat
  for ~prefix: +List<Bool>
  for ~cap: Nat
  for ~fuel: Nat
  for ~leaf_sound: Recursive.LeafSound(~Bound.RowQuery,~Row.model(~Bound.RowQuery,~population),~Bound.row_leaf,quota,
    Bound.RowQuery{full_height(cap),Upper.masks(10n,prefix),cap,fuel})
  for enough: {Nat.is_le(1n,quota) == True{} : Bool}
  Correction.Sound(1n+quota,Row.model(~Bound.RowQuery,~population,Bound.RowQuery{full_height(cap),Upper.masks(10n,prefix),cap,fuel},7n,0,0),
    Bound.corrected_fixed(quota,full_height(cap),Upper.masks(10n,prefix),cap,fuel))

# Guarantees: canonical charged leaf counts imply the physical seven-row count for the charged correction traversal at any positive quota.
# Why it matters: the charged and plain counters share the reference population and the checked row partition.
law codec_roof_charged_corrected_relaxed_population:
  for ~quota: Nat
  for ~prefix: +List<Bool>
  for ~cap: Nat
  for ~fuel: Nat
  for ~leaf_sound: Recursive.LeafSound(~Bound.RowQuery,~Row.model(~Bound.RowQuery,~population),~Bound.charged_leaf,quota,
    Bound.RowQuery{full_height(cap),Upper.masks(10n,prefix),cap,fuel})
  for enough: {Nat.is_le(1n,quota) == True{} : Bool}
  Correction.Sound(1n+quota,Row.model(~Bound.RowQuery,~population,Bound.RowQuery{full_height(cap),Upper.masks(10n,prefix),cap,fuel},7n,0,0),
    Bound.corrected_fixed_with(~Bound.charged_leaf,quota,full_height(cap),Upper.masks(10n,prefix),cap,fuel))
