import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofBandRows.bend as Logic
import ./CodecRoofFrontierRoll.bend as FrontierProof
import ./CodecRoofFrontierLaws.bend as Native
import ./CodecRoofStageBudget.bend as Width
import ./CodecRoofTraceChoiceLaws.bend as Choice
import ./CodecRoofTraceRoll.bend as RollProof
import ./CodecRoofTraceRollLaws.bend as Roll
import ./CodecRoofUpperLaws.bend as Cursor
import ./CodecRoofUpperTraceLaws.bend as Trace
import ./CodecRoofUpperWordsLaws.bend as Words
import ./CodecRoofTraceRoofLaws.bend as Laws

def planned(+choices: +List<+List<Upper.Byte>>,+plans: +List<+List<Game.Shape>>,
  width: {List.length(&2,+List<Upper.Byte>,choices) == List.length(&2,+List<Game.Shape>,plans) : Nat}) ->
  {Roll.plans(Upper.stages(choices,plans)) == plans : +List<+List<Game.Shape>>}:
  match choices plans:
    case Nil{} Nil{}: {==}
    case Con{_,more} Nil{}: {==}
    case Nil{} Con{shapes,tail}:
      Empty.absurd({[] == Con{shapes,tail} : +List<+List<Game.Shape>>},
        RollProof.odd_length(List.length(&2,+List<Game.Shape>,tail),width))
    case Con{_,+rest} Con{+shapes,+tail}:
      +planned_count = List.length(&2,+List<Game.Shape>,tail)
      +choice_count = List.length(&2,+List<Upper.Byte>,rest)
      Equal.cong(+List<+List<Game.Shape>>,+List<+List<Game.Shape>>,ps => Con{shapes,ps},Roll.plans(Upper.stages(rest,tail)),tail,
        planned(rest,tail,Equal.cong(Nat,Nat,A.predecessor,1n+choice_count,1n+planned_count,width)))

def exact_plans(+prefix: +List<Bool>,+plans: +List<+List<Game.Shape>>,
  n: {List.length(&2,+List<Game.Shape>,plans) == 10n : Nat}) ->
  {Roll.plans(Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans)) == plans : +List<+List<Game.Shape>>}:
  +fixed = Upper.masks(10n,prefix)
  +choices = Upper.columns(fixed)
  +width = List.length(&2,+List<Upper.Byte>,choices)
  +registered = List.length(&2,+List<Game.Shape>,plans)
  +count = Equal.trans(Nat,width,List.length(&2,Count.Fixed,fixed),10n,Width.columns_length(fixed),Width.masks_length(10n,prefix))
  planned(choices,plans,Equal.trans(Nat,width,10n,registered,count,Equal.sym(Nat,registered,10n,n)))

def selection_length(+stages: +List<Upper.Stage>,+layout: Words.Layout(),+word: +List<Upper.Byte>,
  exact: Choice.Selection(stages,layout,Some{word})) ->
  {List.length(&2,Upper.Byte,word) == List.length(&2,Upper.Stage,stages) : Nat}:
  (_,amount) = exact
  amount

def transport_selection(+stages: +List<Upper.Stage>,+layout: Words.Layout(),+word: +List<Upper.Byte>,
  selection: Maybe<&2,+List<Upper.Byte>>,picked: {selection == Some{word} : Maybe<&2,+List<Upper.Byte>>},
  exact: Choice.Selection(stages,layout,selection)) -> Choice.Selection(stages,layout,Some{word}):
  %picked : Choice.Selection(stages,layout,_)
  exact

def continues(blocked: Bool,+cursor: Upper.Cursor) ->
  {Roll.ceiling_pass(Trace.open_after(blocked,_ => Some{cursor})) ==
    Bool.and(Frontier.separated(Roll.runs(cursor)),Bool.not(blocked)) : Bool}:
  match blocked:
    case False{}: Equal.sym(Bool,Bool.and(Frontier.separated(Roll.runs(cursor)),True{}),Frontier.separated(Roll.runs(cursor)),
      Logic.and_true(Frontier.separated(Roll.runs(cursor))))
    case True{}: Equal.sym(Bool,Bool.and(Frontier.separated(Roll.runs(cursor)),False{}),False{},
      Logic.and_false(Frontier.separated(Roll.runs(cursor))))

def row_equivalence(+roof: Game.Board,+word: +List<Upper.Byte>,columns: {Roll.lanes(word) == Cells.columns(roof) : +List<U32>}) ->
  {Frontier.separated(Roll.runs(Cursor.append_word(word,Upper.initial()))) == Roof.gapped(roof) : Bool}:
  +row = Cells.row_bits(Roll.lanes(word),19n)
  +canonical = Cells.row_observation(roof,19n)
  +old = Frontier.ceiling(row,Frontier.Leading{})
  +next = Frontier.ceiling(canonical,Frontier.Leading{})
  Equal.trans(Bool,Frontier.separated(Roll.runs(Cursor.append_word(word,Upper.initial()))),old,Roof.gapped(roof),
    Roll.codec_roof_chosen_run_ceiling_exact(word,Upper.initial()),
    Equal.trans(Bool,old,next,Roof.gapped(roof),
      Equal.cong(+List<U32>,Bool,cs => Frontier.ceiling(Cells.row_bits(cs,19n),Frontier.Leading{}),Roll.lanes(word),Cells.columns(roof),columns),
      Native.codec_roof_frontier_ceiling_exact(canonical)))

def rolling_gate(+roof: Game.Board,+word: +List<Upper.Byte>,+stages: +List<Upper.Stage>,+plans: +List<+List<Game.Shape>>,
  +border: Frontier.Border,+length: {List.length(&2,Upper.Byte,word) == List.length(&2,Upper.Stage,stages) : Nat},
  shape: {Roll.plans(stages) == plans : +List<+List<Game.Shape>>},
  +columns: {Roll.lanes(word) == Cells.columns(roof) : +List<U32>}) ->
  {Roll.ceiling_pass(Roll.wall(border,Choice.run(stages,word,Upper.initial()))) == Laws.rolling_excluded(roof,Frontier.Plan{plans,border}) : Bool}:
  +target = Laws.rolling_excluded(roof,Frontier.Plan{plans,border})
  +lanes = Roll.lanes(word)
  +parts = Roll.plans(stages)
  +root = Roll.window(0,Upper.initial())
  +blocked = Frontier.word(lanes,root,parts,border)
  +reshaped = Frontier.word(Cells.columns(roof),root,parts,border)
  +reference = Frontier.with_plan(roof,Frontier.Plan{plans,border})
  +passed = Frontier.separated(Roll.runs(Cursor.append_word(word,Upper.initial())))
  +cap = Cursor.append_word(word,Upper.initial())
  +wall = Roll.wall(border,Choice.run(stages,word,Upper.initial()))
  +decided = Trace.open_after(blocked,_ => Some{cap})
  +seen = Equal.trans(Bool,blocked,reshaped,reference,
    Equal.cong(+List<U32>,Bool,cs => Frontier.word(cs,root,parts,border),lanes,Cells.columns(roof),columns),
    Equal.cong(+List<+List<Game.Shape>>,Bool,ps => Frontier.word(Cells.columns(roof),root,ps,border),parts,plans,shape))
  +geometry = Equal.cong(Maybe<&2,Upper.Cursor>,Bool,Roll.ceiling_pass,wall,decided,
    Roll.codec_roof_chosen_run_rolling_exact(stages,word,Upper.initial(),0,border,length))
  Equal.trans(Bool,Roll.ceiling_pass(wall),Roll.ceiling_pass(decided),target,geometry,
    Equal.trans(Bool,Roll.ceiling_pass(decided),Bool.and(passed,Bool.not(blocked)),target,continues(blocked,cap),
      Logic.and_cong(passed,Bool.not(blocked),Roof.gapped(roof),Bool.not(reference),row_equivalence(roof,word,columns),
        Equal.cong(Bool,Bool,Bool.not,blocked,reference,seen))))

def selected_resolve(+stages: +List<Upper.Stage>,+layout: Words.Layout(),+word: +List<Upper.Byte>,
  picked: {Choice.selected(stages,Upper.head_options(stages),layout) == Some{word} : Maybe<&2,+List<Upper.Byte>>}) ->
  {Trace.follow(stages,Upper.head_options(stages),Upper.initial(),layout) == Choice.run(stages,word,Upper.initial()) : Maybe<&2,Upper.Cursor>}:
  +chosen = Choice.selected(stages,Upper.head_options(stages),layout)
  +replay = Trace.follow(stages,Upper.head_options(stages),Upper.initial(),layout)
  +parsed = Choice.resolved(stages,Upper.initial(),chosen)
  Equal.trans(Maybe<&2,Upper.Cursor>,replay,parsed,Choice.run(stages,word,Upper.initial()),
    Choice.codec_roof_upper_trace_selected_word(stages,Upper.head_options(stages),Upper.initial(),layout),
    Equal.cong(Maybe<&2,+List<Upper.Byte>>,Maybe<&2,Upper.Cursor>,Choice.resolved(stages,Upper.initial()),chosen,Some{word},picked))

def plan_layers(plan: Frontier.Plan) -> +List<+List<Game.Shape>>:
  Frontier.Plan{layers,_} = plan
  layers

def prepared(+roof: Game.Board,+prefix: +List<Bool>,+layout: Words.Layout(),+word: +List<Upper.Byte>,plan: Frontier.Plan,
  length: {List.length(&2,+List<Game.Shape>,plan_layers(plan)) == 10n : Nat},
  +picked: {Choice.selected(Words.prefix_schedule(prefix,plan),Upper.head_options(Words.prefix_schedule(prefix,plan)),layout) == Some{word} : Maybe<&2,+List<Upper.Byte>>},
  +columns: {Roll.lanes(word) == Cells.columns(roof) : +List<U32>}) ->
  {Laws.roof_trace(prefix,layout,plan) == Laws.rolling_excluded(roof,plan) : Bool}:
  match plan:
    case Frontier.Plan{+layers,+border}:
      +stages = Upper.stages(Upper.columns(Upper.masks(10n,prefix)),layers)
      +options = Upper.head_options(stages)
      +chosen = Choice.selected(stages,options,layout)
      +same_length = selection_length(stages,layout,word,transport_selection(stages,layout,word,chosen,picked,
        Choice.codec_roof_upper_selected_word_shape(stages,options,layout)))
      +observed = Trace.follow(stages,options,Upper.initial(),layout)
      +checked = Choice.run(stages,word,Upper.initial())
      +seen = Roll.ceiling_pass(Roll.wall(border,observed))
      +target = Roll.ceiling_pass(Roll.wall(border,checked))
      Equal.trans(Bool,seen,target,Laws.rolling_excluded(roof,Frontier.Plan{layers,border}),
        Equal.cong(Maybe<&2,Upper.Cursor>,Bool,result => Roll.ceiling_pass(Roll.wall(border,result)),observed,checked,selected_resolve(stages,layout,word,picked)),
        rolling_gate(roof,word,stages,layers,border,same_length,exact_plans(prefix,layers,length),columns))

def Laws.codec_roof_compiled_trace_rolling(prefix,layout,word,roof,picked,columns):
  prepared(roof,prefix,layout,word,Frontier.compile(),{==},picked,columns)

def canonical(+roof: Game.Board,+seen: Bool,rolling: {seen == Laws.rolling_excluded(roof,Frontier.compile()) : Bool},
  exact: {Frontier.rolling(roof) == Roof.possible(roof) : Bool}) -> {seen == Roof.excluded(roof) : Bool}:
  %exact : {seen == Bool.and(Roof.gapped(roof),Bool.not(_)) : Bool}
  rolling

def Laws.codec_roof_compiled_trace_excludes(prefix,layout,word,roof,picked,columns):
  canonical(roof,Laws.roof_trace(prefix,layout,Frontier.compile()),Laws.codec_roof_compiled_trace_rolling(prefix,layout,word,roof,picked,columns),
    Native.codec_roof_frontier_rolling_exact(roof))
