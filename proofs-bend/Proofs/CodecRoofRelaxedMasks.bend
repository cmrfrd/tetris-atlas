import Base
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofMergeLaws.bend as Merge
import ./CodecRoofPrefix.bend as Logic
import ./CodecRoofPrefixLaws.bend as Prefix
import ./CodecRoofRelaxedMasksLaws.bend as Laws
import ./CodecRoofRelaxedPopulation.bend as PopulationProof
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row
import ./CodecRoofUnionLaws.bend as Weight

def columns_reverse(+ones: U32,+zeros: U32,columns: +List<U32>,+suffix: +List<U32>) ->
  {Row.fits(List.reverse.go(&2,U32,columns,suffix),ones,zeros) ==
    Bool.and(Row.fits(columns,ones,zeros),Row.fits(suffix,ones,zeros)) : Bool}:
  match columns:
    case Nil{}: {==}
    case Con{+bits,+tail}:
      +x = Upper.matches(bits,ones,zeros)
      +y = Row.fits(tail,ones,zeros)
      +z = Row.fits(suffix,ones,zeros)
      Equal.trans(Bool,Row.fits(List.reverse.go(&2,U32,tail,Con{bits,suffix}),ones,zeros),Bool.and(y,Bool.and(x,z)),Bool.and(Bool.and(x,y),z),
        columns_reverse(ones,zeros,tail,Con{bits,suffix}),
        Equal.trans(Bool,Bool.and(y,Bool.and(x,z)),Bool.and(Bool.and(y,x),z),Bool.and(Bool.and(x,y),z),
          Logic.and_assoc(y,x,z),Equal.cong(Bool,Bool,flag => Bool.and(flag,z),Bool.and(y,x),Bool.and(x,y),Logic.and_comm(y,x))))

def and_true(a: Bool) -> {Bool.and(a,True{}) == a : Bool}:
  match a:
    case False{}: {==}
    case True{}: {==}

def reversed_fits(+ones: U32,+zeros: U32,+columns: +List<U32>) ->
  {Row.fits(List.reverse(&2,U32,columns),ones,zeros) == Row.fits(columns,ones,zeros) : Bool}:
  +ok = Row.fits(columns,ones,zeros)
  Equal.trans(Bool,Row.fits(List.reverse(&2,U32,columns),ones,zeros),Bool.and(ok,True{}),ok,
    columns_reverse(ones,zeros,columns,[]),and_true(ok))

def choose(accepted: Bool,suffix: +List<Row.Entry>,selected: +List<Row.Entry>) -> +List<Row.Entry>:
  match accepted:
    case False{}: suffix
    case True{}: selected

def flat_record(ok: Bool,+suffix: +List<Row.Entry>) ->
  {suffix == choose(ok,suffix,suffix) : +List<Row.Entry>}:
  match ok:
    case False{}: {==}
    case True{}: {==}

def put_record(ok: Bool,+entry: Row.Entry,+suffix: +List<Row.Entry>) ->
  {List.filter.put(Row.Entry,entry,suffix,ok) == choose(ok,suffix,Con{entry,suffix}) : +List<Row.Entry>}:
  match ok:
    case False{}: {==}
    case True{}: {==}

def record_filter(+ones: U32,+zeros: U32,accepted: Bool,layout: +List<U32>,+weight: Nat,+suffix: +List<Row.Entry>) ->
  {Laws.select(ones,zeros,Relaxed.record(accepted,layout,weight,suffix)) ==
    choose(Row.fits(layout,ones,zeros),Laws.select(ones,zeros,suffix),
      Relaxed.record(accepted,layout,weight,Laws.select(ones,zeros,suffix))) : +List<Row.Entry>}:
  match accepted layout:
    case False{} Nil{}: {==}
    case True{} Nil{}: {==}
    case False{} Con{+head,+tail}:
      flat_record(Row.fits(Con{head,tail},ones,zeros),Laws.select(ones,zeros,suffix))
    case True{} Con{+head,+tail}:
      put_record(Row.fits(Con{head,tail},ones,zeros),Row.Entry{head,tail,weight},Laws.select(ones,zeros,suffix))

def select_step(+ones: U32,+zeros: U32,prior: Bool,hit: Bool,blocked: Bool,
  -branch: +List<Row.Entry> -> +List<Row.Entry>,+siblings: +List<Row.Entry>,+suffix: +List<Row.Entry>,+mapped_siblings: +List<Row.Entry>,
  -mapped: +List<Row.Entry> -> +List<Row.Entry>,
  sibling_count: {Laws.select(ones,zeros,siblings) == choose(prior,suffix,mapped_siblings) : +List<Row.Entry>},
  branch_count: {Laws.select(ones,zeros,branch(siblings)) == choose(Bool.and(hit,prior),Laws.select(ones,zeros,siblings),mapped(Laws.select(ones,zeros,siblings))) : +List<Row.Entry>}) ->
  {Laws.select(ones,zeros,Relaxed.visit(blocked,siblings,branch)) ==
    choose(prior,suffix,Relaxed.visit(Bool.or(Bool.not(hit),blocked),mapped_siblings,mapped)) : +List<Row.Entry>}:
  match prior hit blocked:
    case False{} _ True{}: sibling_count
    case False{} False{} False{}:
      Equal.trans(+List<Row.Entry>,Laws.select(ones,zeros,branch(siblings)),Laws.select(ones,zeros,siblings),suffix,branch_count,sibling_count)
    case False{} True{} False{}:
      Equal.trans(+List<Row.Entry>,Laws.select(ones,zeros,branch(siblings)),Laws.select(ones,zeros,siblings),suffix,branch_count,sibling_count)
    case True{} False{} True{}: sibling_count
    case True{} True{} True{}: sibling_count
    case True{} False{} False{}:
      Equal.trans(+List<Row.Entry>,Laws.select(ones,zeros,branch(siblings)),Laws.select(ones,zeros,siblings),mapped_siblings,branch_count,sibling_count)
    case True{} True{} False{}:
      Equal.trans(+List<Row.Entry>,Laws.select(ones,zeros,branch(siblings)),mapped(Laws.select(ones,zeros,siblings)),mapped(mapped_siblings),
        branch_count,Equal.cong(+List<Row.Entry>,+List<Row.Entry>,mapped,Laws.select(ones,zeros,siblings),mapped_siblings,sibling_count))

def byte_bits(byte: Upper.Byte) -> U32:
  Upper.Byte{bits,_,_} = byte
  bits

def expand_masked(hit: Bool,head: Upper.Byte,+later: +List<Upper.Byte>,+full: +List<Upper.Byte>,+shapes: +List<Game.Shape>,
  +tail: +List<Upper.Stage>,+cursor: Upper.Cursor,+reversed: +List<U32>,+query: Relaxed.Query,+rest: +List<Row.Entry>) ->
  {Relaxed.enumerate(Con{Upper.Stage{full,shapes},tail},List.filter.put(Upper.Byte,head,later,hit),cursor,reversed,query,rest) ==
    Relaxed.visit(Bool.or(Bool.not(hit),Frontier.possible(Upper.window(cursor,head),shapes)),
      Relaxed.enumerate(Con{Upper.Stage{full,shapes},tail},later,cursor,reversed,query,rest),
      next => Relaxed.enumerate(tail,Upper.head_options(tail),Upper.join(cursor,head),Con{byte_bits(head),reversed},query,next)) : +List<Row.Entry>}:
  match hit head:
    case False{} Upper.Byte{_,_,_}: {==}
    case True{} Upper.Byte{_,_,_}: {==}

def map_head(+ones: U32,+zeros: U32,stages: +List<Upper.Stage>) ->
  {Prefix.refine(ones,zeros,Upper.head_options(stages)) == Upper.head_options(Laws.stages(ones,zeros,stages)) : +List<Upper.Byte>}:
  match stages:
    case Nil{}: {==}
    case Con{Upper.Stage{_,_},_}: {==}

def filter_terminal(+ones: U32,+zeros: U32,+accepted: Bool,+reversed: +List<U32>,+weight: Nat,+suffix: +List<Row.Entry>) ->
  {Laws.select(ones,zeros,Relaxed.record(accepted,List.reverse(&2,U32,reversed),weight,suffix)) ==
    choose(Row.fits(reversed,ones,zeros),Laws.select(ones,zeros,suffix),
      Relaxed.record(accepted,List.reverse(&2,U32,reversed),weight,Laws.select(ones,zeros,suffix))) : +List<Row.Entry>}:
  +layout = List.reverse(&2,U32,reversed)
  +out = Laws.select(ones,zeros,suffix)
  +test = Row.fits(layout,ones,zeros)
  +ok = Row.fits(reversed,ones,zeros)
  +keep = Relaxed.record(accepted,layout,weight,out)
  Equal.trans(+List<Row.Entry>,Laws.select(ones,zeros,Relaxed.record(accepted,layout,weight,suffix)),choose(test,out,keep),choose(ok,out,keep),
    record_filter(ones,zeros,accepted,layout,weight,suffix),
    Equal.cong(Bool,+List<Row.Entry>,flag => choose(flag,out,keep),test,ok,reversed_fits(ones,zeros,reversed)))

def filter_child(+ones: U32,+zeros: U32,+tail: +List<Upper.Stage>,+cursor: Upper.Cursor,+path: +List<U32>,
  +query: Relaxed.Query,+rest: +List<Row.Entry>,
  known: {Laws.select(ones,zeros,Relaxed.enumerate(tail,Upper.head_options(tail),cursor,path,query,rest)) ==
    choose(Row.fits(path,ones,zeros),Laws.select(ones,zeros,rest),
      Relaxed.enumerate(Laws.stages(ones,zeros,tail),Prefix.refine(ones,zeros,Upper.head_options(tail)),cursor,path,query,Laws.select(ones,zeros,rest))) : +List<Row.Entry>}) ->
  {Laws.select(ones,zeros,Relaxed.enumerate(tail,Upper.head_options(tail),cursor,path,query,rest)) ==
    choose(Row.fits(path,ones,zeros),Laws.select(ones,zeros,rest),
      Relaxed.enumerate(Laws.stages(ones,zeros,tail),Upper.head_options(Laws.stages(ones,zeros,tail)),cursor,path,query,Laws.select(ones,zeros,rest))) : +List<Row.Entry>}:
  +target = Laws.stages(ones,zeros,tail)
  +kept = Laws.select(ones,zeros,rest)
  +test = Row.fits(path,ones,zeros)
  +options = Prefix.refine(ones,zeros,Upper.head_options(tail))
  +next = Upper.head_options(target)
  Equal.trans(+List<Row.Entry>,Laws.select(ones,zeros,Relaxed.enumerate(tail,Upper.head_options(tail),cursor,path,query,rest)),
    choose(test,kept,Relaxed.enumerate(target,options,cursor,path,query,kept)),
    choose(test,kept,Relaxed.enumerate(target,next,cursor,path,query,kept)),known,
    Equal.cong(+List<Upper.Byte>,+List<Row.Entry>,opts => choose(test,kept,Relaxed.enumerate(target,opts,cursor,path,query,kept)),
      options,next,map_head(ones,zeros,tail)))

def filter_options(+ones: U32,+zeros: U32,+stages: +List<Upper.Stage>,options: +List<Upper.Byte>,
  +cursor: Upper.Cursor,+reversed: +List<U32>,+query: Relaxed.Query,+rest: +List<Row.Entry>) ->
  {Laws.select(ones,zeros,Relaxed.enumerate(stages,options,cursor,reversed,query,rest)) ==
    choose(Row.fits(reversed,ones,zeros),Laws.select(ones,zeros,rest),
      Relaxed.enumerate(Laws.stages(ones,zeros,stages),Prefix.refine(ones,zeros,options),cursor,reversed,query,Laws.select(ones,zeros,rest))) : +List<Row.Entry>}:
  match stages options:
    case Nil{} _:
      Upper.Cursor{_,_,_,_,holes,cells} = cursor
      Relaxed.Query{lower,cap,border} = query
      filter_terminal(ones,zeros,Merge.roof_only(cursor,border),reversed,Budget.every(lower,120n,120n,0n,holes,cells,cap,2n),rest)
    case Con{_,_} Nil{}:
      flat_record(Row.fits(reversed,ones,zeros),Laws.select(ones,zeros,rest))
    case Con{Upper.Stage{+all,+shapes},+tail} Con{Upper.Byte{+bits,+holes,+cells},+later}:
      +head : Upper.Byte = Upper.Byte{bits,holes,cells}
      +source : +List<Upper.Stage> = Con{Upper.Stage{all,shapes},tail}
      +prior = Row.fits(reversed,ones,zeros)
      +hit = Prefix.follows(ones,zeros,head)
      +blocked = Frontier.possible(Upper.window(cursor,head),shapes)
      +next = Upper.join(cursor,head)
      +path : +List<U32> = Con{bits,reversed}
      +target = Laws.stages(ones,zeros,tail)
      +refined : +List<Upper.Stage> = Con{Upper.Stage{Prefix.refine(ones,zeros,all),shapes},target}
      +children = Upper.head_options(tail)
      +after = Laws.select(ones,zeros,rest)
      +siblings = Relaxed.enumerate(source,later,cursor,reversed,query,rest)
      +filtered_later = Prefix.refine(ones,zeros,later)
      +mapped_siblings = Relaxed.enumerate(refined,filtered_later,cursor,reversed,query,after)
      -branch : +List<Row.Entry> -> +List<Row.Entry> = suffix => Relaxed.enumerate(tail,children,next,path,query,suffix)
      -mapped : +List<Row.Entry> -> +List<Row.Entry> =
        suffix => Relaxed.enumerate(target,Upper.head_options(target),next,path,query,suffix)
      -step = Relaxed.visit(Bool.or(Bool.not(hit),blocked),mapped_siblings,mapped)
      +result = Relaxed.enumerate(refined,Prefix.refine(ones,zeros,options),cursor,reversed,query,after)
      +raw = Relaxed.enumerate(source,options,cursor,reversed,query,rest)
      Equal.trans(+List<Row.Entry>,Laws.select(ones,zeros,raw),choose(prior,after,step),choose(prior,after,result),
        select_step(ones,zeros,prior,hit,blocked,branch,siblings,after,mapped_siblings,mapped,
          filter_options(ones,zeros,source,later,cursor,reversed,query,rest),
          filter_child(ones,zeros,tail,next,path,query,siblings,
            filter_options(ones,zeros,tail,children,next,path,query,siblings))),
        Equal.cong(+List<Row.Entry>,+List<Row.Entry>,chosen => choose(prior,after,chosen),step,result,
          Equal.sym(+List<Row.Entry>,result,step,
            expand_masked(hit,head,filtered_later,Prefix.refine(ones,zeros,all),shapes,target,cursor,reversed,query,after))))

def compiled_stages(+ones: U32,+zeros: U32,options: +List<+List<Upper.Byte>>,shapes: +List<+List<Game.Shape>>) ->
  {Upper.stages(Prefix.refine_board(ones,zeros,options),shapes) == Laws.stages(ones,zeros,Upper.stages(options,shapes)) : +List<Upper.Stage>}:
  match options shapes:
    case Nil{} _: {==}
    case Con{_,_} Nil{}: {==}
    case Con{+head,+tail} Con{+first,+later}:
      Equal.cong(+List<Upper.Stage>,+List<Upper.Stage>,rest => Con{Upper.Stage{Prefix.refine(ones,zeros,head),first},rest},
        Upper.stages(Prefix.refine_board(ones,zeros,tail),later),Laws.stages(ones,zeros,Upper.stages(tail,later)),compiled_stages(ones,zeros,tail,later))

def compiled_mask(+ones: U32,+zeros: U32,+fixed: +List<Count.Fixed>,+shapes: +List<+List<Game.Shape>>) ->
  {Upper.stages(Bound.columns(fixed,ones,zeros),shapes) ==
    Laws.stages(ones,zeros,Upper.stages(Upper.columns(fixed),shapes)) : +List<Upper.Stage>}:
  +source = Upper.columns(fixed)
  +actual = Bound.columns(fixed,ones,zeros)
  +refined = Prefix.refine_board(ones,zeros,source)
  Equal.trans(+List<Upper.Stage>,Upper.stages(actual,shapes),Upper.stages(refined,shapes),Laws.stages(ones,zeros,Upper.stages(source,shapes)),
    Equal.cong(+List<+List<Upper.Byte>>,+List<Upper.Stage>,options => Upper.stages(options,shapes),actual,refined,
      Prefix.codec_roof_prefix_row_schedule_refined(fixed,ones,zeros)),
    compiled_stages(ones,zeros,source,shapes))

def filtered_start(+ones: U32,+zeros: U32,+schedule: +List<Upper.Stage>,+query: Relaxed.Query) ->
  {Relaxed.from_stages(query,Laws.stages(ones,zeros,schedule)) ==
    Laws.select(ones,zeros,Relaxed.from_stages(query,schedule)) : +List<Row.Entry>}:
  +source = Relaxed.from_stages(query,schedule)
  +target = Relaxed.from_stages(query,Laws.stages(ones,zeros,schedule))
  Equal.sym(+List<Row.Entry>,Laws.select(ones,zeros,source),target,
    filter_child(ones,zeros,schedule,Upper.initial(),[],query,[],
      filter_options(ones,zeros,schedule,Upper.head_options(schedule),Upper.initial(),[],query,[])))

def scheduled_filter(+ones: U32,+zeros: U32,+query: Relaxed.Query,+source: +List<Upper.Stage>,+actual: +List<Upper.Stage>,
  same: {actual == Laws.stages(ones,zeros,source) : +List<Upper.Stage>}) ->
  {Relaxed.from_stages(query,actual) == Laws.select(ones,zeros,Relaxed.from_stages(query,source)) : +List<Row.Entry>}:
  +target = Laws.stages(ones,zeros,source)
  Equal.trans(+List<Row.Entry>,Relaxed.from_stages(query,actual),Relaxed.from_stages(query,target),
    Laws.select(ones,zeros,Relaxed.from_stages(query,source)),
    Equal.cong(+List<Upper.Stage>,+List<Row.Entry>,stages => Relaxed.from_stages(query,stages),actual,target,same),
    filtered_start(ones,zeros,source,query))

def Laws.codec_roof_relaxed_masked_population(fixed,shapes,query,ones,zeros):
  scheduled_filter(ones,zeros,query,
    Upper.stages(Upper.columns(fixed),shapes),Upper.stages(Bound.columns(fixed,ones,zeros),shapes),compiled_mask(ones,zeros,fixed,shapes))

def selected_weight(ok: Bool,+first: U32,+rest: +List<U32>,+weight: Nat,+suffix: +List<Row.Entry>) ->
  {Laws.mass(List.filter.put(Row.Entry,Row.Entry{first,rest,weight},suffix,ok)) ==
    Nat.add(Weight.charge(ok,weight),Laws.mass(suffix)) : Nat}:
  match ok:
    case False{}: {==}
    case True{}: {==}

def select_mass(+ones: U32,+zeros: U32,entries: +List<Row.Entry>) ->
  {Laws.mass(Laws.select(ones,zeros,entries)) == Row.count(0n,ones,zeros,entries) : Nat}:
  match entries:
    case Nil{}: {==}
    case Con{Row.Entry{+first,+rest,+weight},+tail}:
      +ok = Row.fits(Con{first,rest},ones,zeros)
      +selected = Laws.select(ones,zeros,tail)
      +part = Weight.charge(ok,weight)
      Equal.trans(Nat,Laws.mass(Laws.select(ones,zeros,entries)),Nat.add(part,Laws.mass(selected)),Nat.add(part,Row.count(0n,ones,zeros,tail)),
        selected_weight(ok,first,rest,weight,selected),
        Equal.cong(Nat,Nat,n => Nat.add(part,n),Laws.mass(selected),Row.count(0n,ones,zeros,tail),select_mass(ones,zeros,tail)))

def Laws.codec_roof_relaxed_masked_mass(fixed,shapes,query,ones,zeros):
  +entries = Relaxed.from_stages(query,Upper.stages(Upper.columns(fixed),shapes))
  +selected = Laws.select(ones,zeros,entries)
  +actual = Relaxed.from_stages(query,Upper.stages(Bound.columns(fixed,ones,zeros),shapes))
  Equal.trans(Nat,Laws.mass(actual),Laws.mass(selected),Row.count(0n,ones,zeros,entries),
    Equal.cong(+List<Row.Entry>,Nat,Laws.mass,actual,selected,Laws.codec_roof_relaxed_masked_population(fixed,shapes,query,ones,zeros)),
    select_mass(ones,zeros,entries))
