import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofMerge.bend as Merge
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
import ./CodecRoofOptionGuard.bend as Guard
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofStageBudget.bend as Width
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofUpperWordsLaws.bend as Words
import ./CodecRoofWeightedPolynomialLaws.bend as Join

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
  +absent: {Guard.available(schedule,choices) == False{} : Bool}) ->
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
        branch_empty(blocked,head,suffix,no_words(tail,Upper.head_options(tail),step,query,Guard.from_head(tail,absent))),
        no_words(here,rest,cursor,query,Guard.any_head(rest,Guard.live(tail),absent)))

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
  +none = Equal.trans(Bool,Guard.live(stages),Laws.allowed(prefix),False{},Guard.keep_options(columns,plans,room),absent)
  no_words(stages,Upper.head_options(stages),Upper.initial(),Words.prefix_query(cap,read,Frontier.Plan{plans,border}),Guard.from_head(stages,none))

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

def correction_route(+lower: Nat,+upper: Nat,+key: Catalog.Key,+fixed: +List<Count.Fixed>,+options: +List<+List<Upper.Byte>>,+cap: Nat,+fuel: Nat) ->
  {Bound.query_exact(lower,upper,True{},False{},False{},key,fixed,options,cap,fuel) ==
    Bound.corrected_fixed(Bound.correction_quota(upper,lower),key,fixed,cap,fuel) : Upper.Receipt}:
  {==}

def merge_result(+key: Catalog.Key,+fixed: +List<Count.Fixed>,+options: +List<+List<Upper.Byte>>,+cap: Nat,+fuel: Nat) -> Upper.Receipt:
  Bound.result(Merge.query(~Merge.key,Band.build(key,12n,fixed),options,Merge.layout(10n),cap,fuel))

def fallback_route(+lower: Nat,+upper: Nat,+key: Catalog.Key,+fixed: +List<Count.Fixed>,+options: +List<+List<Upper.Byte>>,+cap: Nat,+fuel: Nat) ->
  {Bound.query_exact(lower,upper,True{},False{},True{},key,fixed,options,cap,fuel) ==
    Bound.fallback(merge_result(key,fixed,options,cap,fuel),
      _ => Bound.corrected_fixed(Bound.correction_quota(upper,lower),key,fixed,cap,fuel)) : Upper.Receipt}:
  {==}

def fall_through(+lower: Nat,+upper: Nat,+key: Catalog.Key,+fixed: +List<Count.Fixed>,+options: +List<+List<Upper.Byte>>,+cap: Nat,+fuel: Nat,
  failed: {merge_result(key,fixed,options,cap,fuel) == Upper.Deferred{} : Upper.Receipt}) ->
  {Bound.query_exact(lower,upper,True{},False{},True{},key,fixed,options,cap,fuel) ==
    Bound.corrected_fixed(Bound.correction_quota(upper,lower),key,fixed,cap,fuel) : Upper.Receipt}:
  -next : Unit -> Upper.Receipt = _ => Bound.corrected_fixed(Bound.correction_quota(upper,lower),key,fixed,cap,fuel)
  Equal.trans(Upper.Receipt,Bound.query_exact(lower,upper,True{},False{},True{},key,fixed,options,cap,fuel),
    Bound.fallback(merge_result(key,fixed,options,cap,fuel),next),
    Bound.corrected_fixed(Bound.correction_quota(upper,lower),key,fixed,cap,fuel),
    fallback_route(lower,upper,key,fixed,options,cap,fuel),
    Equal.cong(Upper.Receipt,Upper.Receipt,first => Bound.fallback(first,next),merge_result(key,fixed,options,cap,fuel),Upper.Deferred{},failed))

def flags(+lower: Nat,+upper: Nat,+key: Catalog.Key,+fixed: +List<Count.Fixed>,+options: +List<+List<Upper.Byte>>,+cap: Nat,+fuel: Nat,
  +legal: Bool,+small: Bool,+medium: Bool,+middle: Bool,ready: {legal == True{} : Bool},big: {small == False{} : Bool},route: {medium == middle : Bool}) ->
  {Bound.query_exact(lower,upper,legal,small,medium,key,fixed,options,cap,fuel) ==
    Bound.query_exact(lower,upper,True{},False{},middle,key,fixed,options,cap,fuel) : Upper.Receipt}:
  %Equal.sym(Bool,legal,True{},ready) :
    {Bound.query_exact(lower,upper,_,small,medium,key,fixed,options,cap,fuel) ==
      Bound.query_exact(lower,upper,True{},False{},middle,key,fixed,options,cap,fuel) : Upper.Receipt}
  %Equal.sym(Bool,small,False{},big) :
    {Bound.query_exact(lower,upper,True{},_,medium,key,fixed,options,cap,fuel) ==
      Bound.query_exact(lower,upper,True{},False{},middle,key,fixed,options,cap,fuel) : Upper.Receipt}
  %Equal.sym(Bool,medium,middle,route) :
    {Bound.query_exact(lower,upper,True{},False{},_,key,fixed,options,cap,fuel) ==
      Bound.query_exact(lower,upper,True{},False{},middle,key,fixed,options,cap,fuel) : Upper.Receipt}
  {==}

def selected_public(+prefix: +List<Bool>,+cap: Nat,+fuel: Nat,+middle: Bool,
  inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool},
  ready: {Laws.allowed(prefix) == True{} : Bool},big: {Laws.small(prefix,fuel) == False{} : Bool},
  route: {Laws.medium(prefix) == middle : Bool}) ->
  {Bound.exact(Laws.key(cap),prefix,fuel) == Bound.query_exact(Digits.lower_quota(),Digits.upper_quota(),True{},False{},middle,Laws.key(cap),Upper.masks(10n,prefix),Upper.columns(Upper.masks(10n,prefix)),cap,fuel) : Upper.Receipt}:
  +fixed = Upper.masks(10n,prefix)
  +columns = Upper.columns(fixed)
  +lower = Digits.lower_quota()
  +upper = Digits.upper_quota()
  +start = Bound.query_exact(lower,upper,Laws.allowed(prefix),Laws.small(prefix,fuel),Laws.medium(prefix),Laws.key(cap),fixed,columns,cap,fuel)
  Equal.trans(Upper.Receipt,Bound.exact(Laws.key(cap),prefix,fuel),start,Bound.query_exact(Digits.lower_quota(),Digits.upper_quota(),True{},False{},middle,Laws.key(cap),Upper.masks(10n,prefix),Upper.columns(Upper.masks(10n,prefix)),cap,fuel),Laws.codec_roof_adaptive_dispatch(prefix,cap,fuel,inside),
    flags(lower,upper,Laws.key(cap),fixed,columns,cap,fuel,Laws.allowed(prefix),Laws.small(prefix,fuel),Laws.medium(prefix),middle,ready,big,route))

def Laws.codec_roof_adaptive_large_correction(prefix,cap,fuel,inside,ready,big,large):
  +fixed = Upper.masks(10n,prefix)
  +columns = Upper.columns(fixed)
  +lower = Digits.lower_quota()
  +upper = Digits.upper_quota()
  +chosen = Bound.query_exact(lower,upper,True{},False{},False{},Laws.key(cap),fixed,columns,cap,fuel)
  +answer = Bound.corrected_fixed(Bound.correction_quota(upper,lower),Laws.key(cap),fixed,cap,fuel)
  Equal.trans(Upper.Receipt,Bound.exact(Laws.key(cap),prefix,fuel),chosen,answer,
    selected_public(prefix,cap,fuel,False{},inside,ready,big,large),
    correction_route(Digits.lower_quota(),Digits.upper_quota(),Laws.key(cap),fixed,Upper.columns(fixed),cap,fuel))

def Laws.codec_roof_adaptive_deferred_correction(prefix,cap,fuel,inside,ready,big,middle,deferred):
  +fixed = Upper.masks(10n,prefix)
  +columns = Upper.columns(fixed)
  +lower = Digits.lower_quota()
  +upper = Digits.upper_quota()
  +chosen = Bound.query_exact(lower,upper,True{},False{},True{},Laws.key(cap),fixed,columns,cap,fuel)
  +answer = Bound.corrected_fixed(Bound.correction_quota(upper,lower),Laws.key(cap),fixed,cap,fuel)
  Equal.trans(Upper.Receipt,Bound.exact(Laws.key(cap),prefix,fuel),chosen,answer,
    selected_public(prefix,cap,fuel,True{},inside,ready,big,middle),
    fall_through(Digits.lower_quota(),Digits.upper_quota(),Laws.key(cap),fixed,Upper.columns(fixed),cap,fuel,deferred))

def select_small(+lower: Nat,+upper: Nat,+key: Catalog.Key,+fixed: +List<Count.Fixed>,+options: +List<+List<Upper.Byte>>,+cap: Nat,+fuel: Nat,
  +legal: Bool,+small: Bool,+medium: Bool,ready: {legal == True{} : Bool},limited: {small == True{} : Bool}) ->
  {Bound.query_exact(lower,upper,legal,small,medium,key,fixed,options,cap,fuel) ==
    Bound.query_exact(lower,upper,True{},True{},medium,key,fixed,options,cap,fuel) : Upper.Receipt}:
  +actual = Bound.query_exact(lower,upper,legal,small,medium,key,fixed,options,cap,fuel)
  +admitted = Bound.query_exact(lower,upper,True{},small,medium,key,fixed,options,cap,fuel)
  +counted = Bound.query_exact(lower,upper,True{},True{},medium,key,fixed,options,cap,fuel)
  Equal.trans(Upper.Receipt,actual,admitted,counted,
    Equal.cong(Bool,Upper.Receipt,open => Bound.query_exact(lower,upper,open,small,medium,key,fixed,options,cap,fuel),legal,True{},ready),
    Equal.cong(Bool,Upper.Receipt,narrow => Bound.query_exact(lower,upper,True{},narrow,medium,key,fixed,options,cap,fuel),small,True{},limited))

def Laws.codec_roof_adaptive_small_dispatch(prefix,cap,fuel,inside,legal,small):
  +key = Laws.key(cap)
  +fixed = Upper.masks(10n,prefix)
  +options = Upper.columns(fixed)
  +medium = Laws.medium(prefix)
  +base = Laws.small(prefix,fuel)
  +route = Bound.query_exact(Digits.lower_quota(),Digits.upper_quota(),Laws.allowed(prefix),base,medium,key,fixed,options,cap,fuel)
  Equal.trans(Upper.Receipt,Bound.exact(key,prefix,fuel),route,Bound.query_exact(Digits.lower_quota(),Digits.upper_quota(),True{},True{},medium,key,fixed,options,cap,fuel),
    Laws.codec_roof_adaptive_dispatch(prefix,cap,fuel,inside),
    select_small(Digits.lower_quota(),Digits.upper_quota(),key,fixed,options,cap,fuel,Laws.allowed(prefix),base,medium,legal,small))

def keep_merge(+lower: Nat,+upper: Nat,+key: Catalog.Key,+fixed: +List<Count.Fixed>,+options: +List<+List<Upper.Byte>>,
  +cap: Nat,+fuel: Nat,+count: Digits.Number,
  exact: {merge_result(key,fixed,options,cap,fuel) == Upper.Exact{count} : Upper.Receipt}) ->
  {Bound.query_exact(lower,upper,True{},False{},True{},key,fixed,options,cap,fuel) == Upper.Exact{count} : Upper.Receipt}:
  -next : Unit -> Upper.Receipt = _ => Bound.corrected_fixed(Bound.correction_quota(upper,lower),key,fixed,cap,fuel)
  Equal.trans(Upper.Receipt,Bound.query_exact(lower,upper,True{},False{},True{},key,fixed,options,cap,fuel),
    Bound.fallback(merge_result(key,fixed,options,cap,fuel),next),Upper.Exact{count},
    fallback_route(lower,upper,key,fixed,options,cap,fuel),
    Equal.cong(Upper.Receipt,Upper.Receipt,first => Bound.fallback(first,next),
      merge_result(key,fixed,options,cap,fuel),Upper.Exact{count},exact))

def Laws.codec_roof_adaptive_merged_exact(prefix,cap,fuel,count,inside,ready,big,medium,exact):
  +key = Laws.key(cap)
  +fixed = Upper.masks(10n,prefix)
  +options = Upper.columns(fixed)
  +lower = Digits.lower_quota()
  +upper = Digits.upper_quota()
  +chosen = Bound.query_exact(lower,upper,True{},False{},True{},key,fixed,options,cap,fuel)
  Equal.trans(Upper.Receipt,Bound.exact(key,prefix,fuel),chosen,Upper.Exact{count},
    selected_public(prefix,cap,fuel,True{},inside,ready,big,medium),
    keep_merge(lower,upper,key,fixed,options,cap,fuel,count,exact))
