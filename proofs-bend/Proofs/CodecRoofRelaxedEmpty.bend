import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofOptionGuard.bend as Guard
import ./CodecRoofRelaxedEmptyLaws.bend as Laws
import ./CodecRoofRepresentative.bend as RepProof
import ./CodecRoofRepresentativeLaws.bend as Rep
import ./CodecRoofRelaxedPopulation.bend as RelaxedProof
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row
import ./CodecRoofStageBudget.bend as Width

def visit_empty(blocked: Bool,+siblings: +List<Row.Entry>,+rest: +List<Row.Entry>,
  -branch: +List<Row.Entry> -> +List<Row.Entry>,same: {siblings == rest : +List<Row.Entry>},
  empty: {branch(siblings) == siblings : +List<Row.Entry>}) ->
  {Relaxed.visit(blocked,siblings,branch) == rest : +List<Row.Entry>}:
  match blocked:
    case True{}: same
    case False{}: Equal.trans(+List<Row.Entry>,branch(siblings),siblings,rest,empty,same)

def skip(stages: +List<Upper.Stage>,options: +List<Upper.Byte>,+cursor: Upper.Cursor,
  +reversed: +List<U32>,+query: Relaxed.Query,+rest: +List<Row.Entry>,
  +absent: {Guard.available(stages,options) == False{} : Bool}) ->
  {Relaxed.enumerate(stages,options,cursor,reversed,query,rest) == rest : +List<Row.Entry>}:
  match stages options:
    case Nil{} _:
      Empty.absurd({Relaxed.enumerate([],options,cursor,reversed,query,rest) == rest : +List<Row.Entry>},
        A.false_true(Equal.sym(Bool,True{},False{},absent)))
    case Con{_,_} Nil{}: {==}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{Upper.Byte{+bits,+holes,+cells},+later}:
      +head : Upper.Byte = Upper.Byte{bits,holes,cells}
      +here : +List<Upper.Stage> = Con{Upper.Stage{all,shapes},tail}
      +siblings = Relaxed.enumerate(here,later,cursor,reversed,query,rest)
      +next = Upper.join(cursor,head)
      +prior : +List<U32> = Con{bits,reversed}
      +descend = Upper.head_options(tail)
      visit_empty(Relaxed.blocked(query,cursor,head,shapes),siblings,rest,
        suffix => Relaxed.enumerate(tail,descend,next,prior,query,suffix),
        skip(here,later,cursor,reversed,query,rest,Guard.any_head(later,Guard.live(tail),absent)),
        skip(tail,descend,next,prior,query,siblings,Guard.from_head(tail,absent)))

def missing(+columns: +List<+List<Upper.Byte>>,+plans: +List<+List<Game.Shape>>,+query: Relaxed.Query,
  fits: {Nat.is_le(List.length(&2,+List<Upper.Byte>,columns),List.length(&2,+List<Game.Shape>,plans)) == True{} : Bool},
  absent: {List.all(&2,+List<Upper.Byte>,Upper.nonempty,columns) == False{} : Bool}) ->
  {Relaxed.from_stages(query,Upper.stages(columns,plans)) == [] : +List<Row.Entry>}:
  +stages = Upper.stages(columns,plans)
  +dead = Equal.trans(Bool,Guard.live(stages),List.all(&2,+List<Upper.Byte>,Upper.nonempty,columns),False{},
    Guard.keep_options(columns,plans,fits),absent)
  skip(stages,Upper.head_options(stages),Upper.initial(),[],query,[],Guard.from_head(stages,dead))

def masked(+prefix: +List<Bool>,+ones: U32,+zeros: U32,+plans: +List<+List<Game.Shape>>,+query: Relaxed.Query,
  +ten: {List.length(&2,+List<Game.Shape>,plans) == 10n : Nat},
  absent: {List.all(&2,+List<Upper.Byte>,Upper.nonempty,Bound.columns(Upper.masks(10n,prefix),ones,zeros)) == False{} : Bool}) ->
  {Relaxed.from_stages(query,Upper.stages(Bound.columns(Upper.masks(10n,prefix),ones,zeros),plans)) == [] : +List<Row.Entry>}:
  +masks = Upper.masks(10n,prefix)
  +columns = Bound.columns(masks,ones,zeros)
  +width = List.length(&2,+List<Upper.Byte>,columns)
  +length = List.length(&2,+List<Game.Shape>,plans)
  +same = Equal.trans(Nat,width,List.length(&2,Count.Fixed,masks),length,
    Width.masked_columns_length(ones,zeros,masks),Equal.trans(Nat,List.length(&2,Count.Fixed,masks),10n,length,
      Width.masks_length(10n,prefix),Equal.sym(Nat,length,10n,ten)))
  missing(columns,plans,query,A.le_left(length,width,length,Equal.sym(Nat,width,length,same),A.le_refl(length)),absent)


def empty_measure(~scan: Merge.StageScan(),+prefix: +List<Bool>,+ones: U32,+zeros: U32,+cap: Nat,+depth: Nat,+fuel: Nat,
  absent: {Laws.allowed(prefix,ones,zeros) == False{} : Bool}) ->
  {Bound.measure_with(~scan,Relaxed.full_height(cap),Upper.masks(10n,prefix),Bound.Restriction{ones,zeros},depth,cap,fuel) ==
    Merge.Report{Upper.Exact{Digits.NumberZero{}},0n,Merge.Size{0n,0n}} : Merge.Report}:
  +key = Relaxed.full_height(cap)
  +fixed = Upper.masks(10n,prefix)
  +options = Bound.columns(fixed,ones,zeros)
  Equal.cong(Bool,Merge.Report,legal => Bound.scan_with(~scan,legal,key,fixed,options,depth,cap,fuel),
    Laws.allowed(prefix,ones,zeros),False{},absent)

def Laws.codec_roof_masked_empty_column(prefix,ones,zeros,cap,depth,fuel,query,absent):
  (masked(prefix,ones,zeros,Rep.checks(Frontier.compile()),query,{==},absent),
    empty_measure(~Merge.scan_layer(~Weights.add,~Merge.relaxed_key),prefix,ones,zeros,cap,depth,fuel,absent))

def Laws.codec_roof_charged_masked_empty_column(prefix,ones,zeros,cap,depth,fuel,query,absent):
  (masked(prefix,ones,zeros,Rep.checks(Frontier.compile()),query,{==},absent),
    empty_measure(~Merge.scan_charged,prefix,ones,zeros,cap,depth,fuel,absent))
