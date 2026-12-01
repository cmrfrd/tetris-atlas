import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofGridPopulation.bend as PopulationProof
import ./CodecRoofGridPopulationLaws.bend as Population
import ./CodecRoofLayoutWeight.bend as LayoutsProof
import ./CodecRoofLayoutWeightLaws.bend as Layouts
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofMissingOptionsLaws.bend as Laws
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofStageBudget.bend as Width
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofUpperWordsLaws.bend as Words
import ./CodecRoofWeightedPolynomialLaws.bend as Join

def live(schedule: +List<Upper.Stage>) -> Bool:
  match schedule:
    case Nil{}: True{}
    case Con{Upper.Stage{choices,_},tail}: Bool.and(Upper.nonempty(choices),live(tail))

def available(schedule: +List<Upper.Stage>,choices: +List<Upper.Byte>) -> Bool:
  match schedule:
    case Nil{}: True{}
    case Con{_,tail}: Bool.and(Upper.nonempty(choices),live(tail))

def from_head(schedule: +List<Upper.Stage>,absent: {live(schedule) == False{} : Bool}) ->
  {available(schedule,Upper.head_options(schedule)) == False{} : Bool}:
  match schedule:
    case Nil{}: absent
    case Con{Upper.Stage{_,_},_}: absent

def any_head(choices: +List<Upper.Byte>,+tail_live: Bool,absent: {tail_live == False{} : Bool}) ->
  {Bool.and(Upper.nonempty(choices),tail_live) == False{} : Bool}:
  match choices:
    case Nil{}: {==}
    case Con{_,_}: absent

def branch_empty(blocked: Bool,+head: Upper.Byte,+next: +List<Words.Layout()>,absent: {next == [] : +List<Words.Layout()>}) ->
  {Words.open_branch(blocked,_ => Words.prefix(head,next)) == [] : +List<Words.Layout()>}:
  match blocked head:
    case True{} _: {==}
    case False{} Upper.Byte{+column,_,_}:
      Equal.cong(+List<Words.Layout()>,+List<Words.Layout()>,Words.columns(column),next,[],absent)

def append_empty(+left: +List<Words.Layout()>,+right: +List<Words.Layout()>,
  first: {left == [] : +List<Words.Layout()>},rest: {right == [] : +List<Words.Layout()>}) ->
  {List.append(&2,Words.Layout(),left,right) == [] : +List<Words.Layout()>}:
  Equal.trans(+List<Words.Layout()>,List.append(&2,Words.Layout(),left,right),right,[],
    Equal.cong(+List<Words.Layout()>,+List<Words.Layout()>,xs => List.append(&2,Words.Layout(),xs,right),left,[],first),rest)

def no_words(schedule: +List<Upper.Stage>,choices: +List<Upper.Byte>,+cursor: Upper.Cursor,+query: Raw.Query,
  +absent: {available(schedule,choices) == False{} : Bool}) ->
  {Words.enumerate(schedule,choices,cursor,query) == [] : +List<Words.Layout()>}:
  match schedule choices:
    case Nil{} _:
      Empty.absurd({Words.finish(Words.accepts(query,cursor)) == [] : +List<Words.Layout()>},
        A.false_true(Equal.sym(Bool,True{},False{},absent)))
    case Con{_,_} Nil{}: {==}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{+head,+rest}:
      +step = Upper.join(cursor,head)
      +suffix = Words.enumerate(tail,Upper.head_options(tail),step,query)
      +blocked = Frontier.possible(Upper.window(cursor,head),shapes)
      +first = Words.open_branch(blocked,_ => Words.prefix(head,suffix))
      +here : +List<Upper.Stage> = Con{Upper.Stage{all,shapes},tail}
      append_empty(first,Words.enumerate(here,rest,cursor,query),
        branch_empty(blocked,head,suffix,no_words(tail,Upper.head_options(tail),step,query,from_head(tail,absent))),
        no_words(here,rest,cursor,query,any_head(rest,live(tail),absent)))

def stage_guard(+choices: +List<Upper.Byte>,+stages: +List<Upper.Stage>,+columns: +List<+List<Upper.Byte>>,
  same: {live(stages) == List.all(&2,+List<Upper.Byte>,Upper.nonempty,columns) : Bool}) ->
  {Bool.and(Upper.nonempty(choices),live(stages)) ==
    List.all(&2,+List<Upper.Byte>,Upper.nonempty,Con{choices,columns}) : Bool}:
  match choices:
    case Nil{}: {==}
    case Con{_,_}: same

def keep_options(columns: +List<+List<Upper.Byte>>,plans: +List<+List<Game.Shape>>,
  fits: {Nat.is_le(List.length(&2,+List<Upper.Byte>,columns),List.length(&2,+List<Game.Shape>,plans)) == True{} : Bool}) ->
  {live(Upper.stages(columns,plans)) == List.all(&2,+List<Upper.Byte>,Upper.nonempty,columns) : Bool}:
  match columns plans:
    case Nil{} _: {==}
    case Con{+choices,+tail} Nil{}:
      Empty.absurd({True{} == List.all(&2,+List<Upper.Byte>,Upper.nonempty,Con{choices,tail}) : Bool},A.false_true(fits))
    case Con{+choices,+tail} Con{_,+more}:
      stage_guard(choices,Upper.stages(tail,more),tail,keep_options(tail,more,fits))

def layer_count(plan: Frontier.Plan) -> Nat:
  Frontier.Plan{layers,_} = plan
  List.length(&2,+List<Game.Shape>,layers)

def matching_plan(+prefix: +List<Bool>,+cap: Nat,+read: U32,plan: Frontier.Plan,
  +rows: {layer_count(plan) == 10n : Nat},
  absent: {Laws.allowed(prefix) == False{} : Bool}) ->
  {Words.from_prefix(prefix,cap,read,plan) == [] : +List<Words.Layout()>}:
  Frontier.Plan{+plans,+border} = plan
  +fixed = Upper.masks(10n,prefix)
  +columns = Upper.columns(fixed)
  +stages = Upper.stages(columns,plans)
  +size = List.length(&2,+List<Upper.Byte>,columns)
  +count = List.length(&2,+List<Game.Shape>,plans)
  +width = Equal.trans(Nat,size,List.length(&2,Count.Fixed,fixed),10n,Width.columns_length(fixed),Width.masks_length(10n,prefix))
  +room = A.le_right(size,10n,count,Equal.sym(Nat,count,10n,rows),A.le_left(10n,size,10n,Equal.sym(Nat,size,10n,width),{==}))
  +none = Equal.trans(Bool,live(stages),Laws.allowed(prefix),False{},keep_options(columns,plans,room),absent)
  no_words(stages,Upper.head_options(stages),Upper.initial(),Words.prefix_query(cap,read,Frontier.Plan{plans,border}),from_head(stages,none))

def Laws.codec_roof_missing_option_layouts(prefix,cap,holes,odd,absent):
  matching_plan(prefix,cap,Layouts.address(holes,odd),Frontier.compile(),{==},absent)

def add_empty(+prefix: +List<Bool>,+model: Polynomial.Polynomial,+area: Nat,+cap: Nat,+modulus: Nat,+holes: Nat,+odd: Bool,
  +prior: Nat,absent: {Laws.allowed(prefix) == False{} : Bool}) ->
  {Layouts.add_layouts(prefix,model,area,cap,modulus,holes,odd,prior) == prior : Nat}:
  +upper = Layouts.layouts(prefix,cap,holes,odd)
  +weight = Layouts.weight(model,area,cap,modulus,holes,odd)
  Equal.cong(+List<Words.Layout()>,Nat,words => Nat.add(Nat.mul(List.length(&2,Words.Layout(),words),weight),prior),
    upper,[],Laws.codec_roof_missing_option_layouts(prefix,cap,holes,odd,absent))

def collect_empty(+prefix: +List<Bool>,+model: Polynomial.Polynomial,+area: Nat,+cap: Nat,+modulus: Nat,count: Nat,+holes: Nat,
  +prior: Nat,+absent: {Laws.allowed(prefix) == False{} : Bool}) ->
  {Layouts.layout_total(prefix,model,area,cap,modulus,count,holes,prior) == prior : Nat}:
  match count:
    case 0n: {==}
    case 1n++k:
      +one = Layouts.add_layouts(prefix,model,area,cap,modulus,holes,False{},prior)
      +both = Layouts.add_layouts(prefix,model,area,cap,modulus,holes,True{},one)
      Equal.trans(Nat,Layouts.layout_total(prefix,model,area,cap,modulus,k,1n+holes,both),both,prior,
        collect_empty(prefix,model,area,cap,modulus,k,1n+holes,both,absent),
        Equal.trans(Nat,both,one,prior,
          add_empty(prefix,model,area,cap,modulus,holes,True{},one,absent),add_empty(prefix,model,area,cap,modulus,holes,False{},prior,absent)))

def length_zero(-D: Data,items: +List<D>,zero: {List.length(&2,D,items) == 0n : Nat}) ->
  {items == [] : +List<D>}:
  match items:
    case Nil{}: {==}
    case Con{+head,+tail}:
      Empty.absurd({Con{head,tail} == [] : +List<D>},A.false_true(Equal.cong(Nat,Bool,n => Nat.is_eq(n,0n),1n+List.length(&2,D,tail),0n,zero)))

def Laws.codec_roof_missing_option_population(prefix,cap,absent):
  +fixed = Upper.masks(10n,prefix)
  +model = Assembly.assembled_model(12n,10n,fixed)
  +area = Join.area(12n,10n)
  +modulus = Join.modulus(10n)
  +limit : Nat = 1n+Terms.max_holes(cap)
  +boards = Population.population(prefix,12n,cap)
  length_zero(Population.FullGrid(12n,10n),boards,
    Equal.trans(Nat,List.length(&2,Population.FullGrid(12n,10n),boards),
      Layouts.layout_total(prefix,model,area,cap,modulus,limit,0n,0n),0n,
      Population.codec_roof_grid_population_length(prefix,12n,cap),
      collect_empty(prefix,model,area,cap,modulus,limit,0n,0n,absent)))

def Laws.codec_roof_adaptive_dispatch(prefix,cap,fuel,inside):
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap}
  Equal.cong(Bool,Upper.Receipt,valid => Bound.exact_domain(key,prefix,fuel,valid),
    Nat.is_le(List.length(&2,Bool,prefix),200n),True{},inside)

def Laws.codec_roof_missing_option_receipt(prefix,cap,fuel,inside,absent):
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap}
  +fixed = Upper.masks(10n,prefix)
  +choices = Upper.columns(fixed)
  +small = Upper.within(choices,Nat.min(fuel,1024n))
  +medium = Upper.within(choices,65536n)
  +selected = Bound.query_exact(Digits.lower_quota(),Digits.upper_quota(),Laws.allowed(prefix),small,medium,key,fixed,choices,cap,fuel)
  Equal.trans(Upper.Receipt,Bound.exact(key,prefix,fuel),selected,Upper.Exact{Digits.NumberZero{}},
    Laws.codec_roof_adaptive_dispatch(prefix,cap,fuel,inside),
    Equal.cong(Bool,Upper.Receipt,ready => Bound.query_exact(Digits.lower_quota(),Digits.upper_quota(),ready,small,medium,key,fixed,choices,cap,fuel),
      Laws.allowed(prefix),False{},absent))
