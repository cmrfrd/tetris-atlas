import Base
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofLayout.bend as Layout
import ./CodecRoofStageBudget.bend as Width
import ./CodecRoofTraceAdmissionLaws.bend as Laws
import ./CodecRoofTraceChoice.bend as ChoiceProof
import ./CodecRoofTraceChoiceLaws.bend as Choice
import ./CodecRoofTraceRange.bend as Range
import ./CodecRoofUpperMembershipLaws.bend as Members
import ./CodecRoofUpperOptions.bend as OptionsProof
import ./CodecRoofUpperTraceLaws.bend as Trace
import ./CodecRoofUpperWordsLaws.bend as Words
import ./Equality.bend as Eq
import ./Height.bend as Height

def accepts_byte(+yes: U32,+no: U32,b: Upper.Byte) -> Bool:
  Upper.Byte{+bits,_,_} = b
  Bool.and(Upper.byte_range(bits),Upper.matches(bits,yes,no))

def AllBytes(+yes: U32,+no: U32,options: +List<Upper.Byte>) -> Data:
  match options:
    case Nil{}: Unit
    case Con{head,tail}: Sigma<&2,&2,{accepts_byte(yes,no,head) == True{} : Bool},_ => AllBytes(yes,no,tail)>

def and_true(a: Bool,+b: Bool,left: {a == True{} : Bool},right: {b == True{} : Bool}) ->
  {Bool.and(a,b) == True{} : Bool}:
  match a:
    case True{}: right
    case False{}: left

def in_range(+offset: Nat,+fit: {Nat.is_le(1n+offset,240n) == True{} : Bool}) ->
  {Upper.byte_range(U32.from_nat(16n+offset)) == True{} : Bool}:
  +code = U32.to_nat(U32.from_nat(16n+offset))
  +wanted : Nat = 16n+offset
  +terms = Bool.and(Nat.is_le(16n,wanted),Nat.is_lt(wanted,256n))
  Equal.trans(Bool,Upper.byte_range(U32.from_nat(wanted)),terms,True{},
    Equal.cong(Nat,Bool,n => Bool.and(Nat.is_le(16n,n),Nat.is_lt(n,256n)),code,wanted,OptionsProof.pack_exact(offset,fit)),
    and_true(Nat.is_le(0n,offset),Nat.is_lt(offset,240n),A.zero_le(offset),A.le_lt(offset,239n,fit)))

def keep_proof(allowed: Bool,+bits: U32,+yes: U32,+no: U32,+tail: +List<Upper.Byte>,
  range: {Upper.byte_range(bits) == True{} : Bool},
  mask: {allowed == Upper.matches(bits,yes,no) : Bool},rest: AllBytes(yes,no,tail)) ->
  AllBytes(yes,no,Upper.keep_byte(allowed,bits,tail)):
  match allowed:
    case False{}: rest
    case True{}:
      (and_true(Upper.byte_range(bits),Upper.matches(bits,yes,no),range,Equal.sym(Bool,True{},Upper.matches(bits,yes,no),mask)),rest)

def options_proof(left: Nat,+yes: U32,+no: U32,+bound: {Nat.is_le(left,240n) == True{} : Bool}) ->
  AllBytes(yes,no,Upper.options(left,yes,no)):
  match left:
    case 0n: Unit{}
    case 1n++k:
      +bits = U32.from_nat(16n+k)
      +smaller = A.le_trans(k,1n+k,240n,A.le_step(k,k,A.le_refl(k)),bound)
      keep_proof(Upper.matches(bits,yes,no),bits,yes,no,Upper.options(k,yes,no),in_range(k,bound),{==},options_proof(k,yes,no,smaller))

def accepted_head(+ones: U32,+zeros: U32,+fixed: +List<Count.Fixed>,+wanted: U32,+rest: Words.Layout(),
  +head: {Bool.and(Upper.byte_range(wanted),Upper.matches(wanted,U32.shrn(ones,12n),U32.shrn(zeros,12n))) == True{} : Bool},
  +tail: {Laws.admitted(fixed,rest) == True{} : Bool}) ->
  {Laws.admitted(Con{Count.Fixed{ones,zeros},fixed},Con{wanted,rest}) == True{} : Bool}:
  +range = Upper.byte_range(wanted)
  +matches = Upper.matches(wanted,U32.shrn(ones,12n),U32.shrn(zeros,12n))
  +later = Upper.tall_bytes(rest)
  +fits = Upper.fits_masks(12n,fixed,rest)
  and_true(Bool.and(range,later),Bool.and(matches,fits),
    and_true(range,later,Eq.and_left(range,matches,head),Eq.and_left(later,fits,tail)),
    and_true(matches,fits,Eq.and_right(range,matches,head),Eq.and_right(later,fits,tail)))

def accepted_choice(+ones: U32,+zeros: U32,+fixed: +List<Count.Fixed>,+byte: Upper.Byte,+wanted: U32,+layout: Words.Layout(),
  selected: Maybe<&2,+List<Upper.Byte>>,
  head: {accepts_byte(U32.shrn(ones,12n),U32.shrn(zeros,12n),byte) == True{} : Bool},
  equal: {Nat.is_eq(U32.to_nat(wanted),Members.code(byte)) == True{} : Bool},
  tail: Laws.Found(fixed,layout,selected)) ->
  Laws.Found(Con{Count.Fixed{ones,zeros},fixed},Con{wanted,layout},Choice.prepend(byte,selected)):
  match byte selected:
    case Upper.Byte{_,_,_} None{}: Unit{}
    case Upper.Byte{+bits,_,_} Some{_}:
      +yes = U32.shrn(ones,12n)
      +no = U32.shrn(zeros,12n)
      +exact = Layout.native_value_injective(wanted,bits,OptionsProof.nat_equal(U32.to_nat(wanted),U32.to_nat(bits),equal))
      +valid = Equal.trans(Bool,Bool.and(Upper.byte_range(wanted),Upper.matches(wanted,yes,no)),Bool.and(Upper.byte_range(bits),Upper.matches(bits,yes,no)),True{},
        Equal.cong(U32,Bool,c => Bool.and(Upper.byte_range(c),Upper.matches(c,yes,no)),wanted,bits,exact),head)
      accepted_head(ones,zeros,fixed,wanted,layout,valid,tail)

def sound_branch(hit: Bool,+ones: U32,+zeros: U32,+fixed: +List<Count.Fixed>,+byte: Upper.Byte,+wanted: U32,+layout: Words.Layout(),
  first: Unit -> Maybe<&2,+List<Upper.Byte>>,-later: Unit -> Maybe<&2,+List<Upper.Byte>>,
  head: {accepts_byte(U32.shrn(ones,12n),U32.shrn(zeros,12n),byte) == True{} : Bool},
  equal: {hit == True{} : Bool} -> {Nat.is_eq(U32.to_nat(wanted),Members.code(byte)) == True{} : Bool},
  can_choose: Unit -> Laws.Found(fixed,layout,first(Unit{})),
  skip: Unit -> Laws.Found(Con{Count.Fixed{ones,zeros},fixed},Con{wanted,layout},later(Unit{}))) ->
  Laws.Found(Con{Count.Fixed{ones,zeros},fixed},Con{wanted,layout},Choice.choose(hit,_ => Choice.prepend(byte,first(Unit{})),later)):
  match hit:
    case False{}: skip(Unit{})
    case True{}: accepted_choice(ones,zeros,fixed,byte,wanted,layout,first(Unit{}),head,equal({==}),can_choose(Unit{}))

def sound_options(+ones: U32,+zeros: U32,+fixed: +List<Count.Fixed>,+stage: Upper.Stage,+tail: +List<Upper.Stage>,
  +wanted: U32,+layout: Words.Layout(),options: +List<Upper.Byte>,
  certified: AllBytes(U32.shrn(ones,12n),U32.shrn(zeros,12n),options),
  +rest: Laws.Found(fixed,layout,Choice.selected(tail,Upper.head_options(tail),layout))) ->
  Laws.Found(Con{Count.Fixed{ones,zeros},fixed},Con{wanted,layout},Choice.selected(Con{stage,tail},options,Con{wanted,layout})):
  match stage options:
    case Upper.Stage{_,_} Nil{}: Unit{}
    case Upper.Stage{+all,+shapes} Con{+byte,+more}:
      (valid,remaining) = certified
      +source : Upper.Stage = Upper.Stage{all,shapes}
      sound_branch(Nat.is_eq(U32.to_nat(wanted),Members.code(byte)),ones,zeros,fixed,byte,wanted,layout,
        _ => Choice.selected(tail,Upper.head_options(tail),layout),
        _ => Choice.selected(Con{source,tail},more,Con{wanted,layout}),valid,eq => eq,_ => rest,
        _ => sound_options(ones,zeros,fixed,source,tail,wanted,layout,more,remaining,rest))

def empty_selection(stage: Upper.Stage,tail: +List<Upper.Stage>,options: +List<Upper.Byte>) ->
  {Choice.selected(Con{stage,tail},options,[]) == None{} : Maybe<&2,+List<Upper.Byte>>}:
  match stage options:
    case Upper.Stage{_,_} Nil{}: {==}
    case Upper.Stage{_,_} Con{_,_}: {==}

def empty_unavailable(+head: Count.Fixed,+rest: +List<Count.Fixed>,+stage: Upper.Stage,+tail: +List<Upper.Stage>,+options: +List<Upper.Byte>) ->
  Laws.Found(Con{head,rest},[],Choice.selected(Con{stage,tail},options,[])):
  +selected = Choice.selected(Con{stage,tail},options,[])
  %Equal.sym(Maybe<&2,+List<Upper.Byte>>,selected,None{},empty_selection(stage,tail,options)) :
    Laws.Found(Con{head,rest},[],_)
  Unit{}

def void_width(+n: Nat,proof: {0n == 1n+n : Nat}) -> Empty:
  A.false_true(Equal.cong(Nat,Bool,k => Nat.is_lt(0n,k),0n,1n+n,proof))

def sound_schedule(fixed: +List<Count.Fixed>,layers: +List<+List<Game.Shape>>,layout: Words.Layout(),
  length: {List.length(&2,Count.Fixed,fixed) == List.length(&2,+List<Game.Shape>,layers) : Nat}) ->
  Laws.Found(fixed,layout,Choice.selected(Upper.stages(Upper.columns(fixed),layers),
    Upper.head_options(Upper.stages(Upper.columns(fixed),layers)),layout)):
  match fixed layers layout:
    case Nil{} _ Nil{}: {==}
    case Nil{} _ Con{_,_}: Unit{}
    case Con{Count.Fixed{ones,zeros},rest} Nil{} Nil{}:
      +n = List.length(&2,Count.Fixed,rest)
      Empty.absurd({Laws.admitted(Con{Count.Fixed{ones,zeros},rest},[]) == True{} : Bool},void_width(n,Equal.sym(Nat,1n+n,0n,length)))
    case Con{Count.Fixed{_,_},_} Nil{} Con{_,_}: Unit{}
    case Con{Count.Fixed{+ones,+zeros},+rest} Con{shapes,more} Nil{}:
      +opts = Upper.options(240n,U32.shrn(ones,12n),U32.shrn(zeros,12n))
      empty_unavailable(Count.Fixed{ones,zeros},rest,Upper.Stage{opts,shapes},Upper.stages(Upper.columns(rest),more),opts)
    case Con{Count.Fixed{+ones,+zeros},+rest} Con{shapes,+layers_tail} Con{wanted,+layout_tail}:
      +yes = U32.shrn(ones,12n)
      +no = U32.shrn(zeros,12n)
      +opts = Upper.options(240n,yes,no)
      +stage : Upper.Stage = Upper.Stage{opts,shapes}
      +tail = Upper.stages(Upper.columns(rest),layers_tail)
      +x = List.length(&2,Count.Fixed,rest)
      +y = List.length(&2,+List<Game.Shape>,layers_tail)
      sound_options(ones,zeros,rest,stage,tail,wanted,layout_tail,opts,options_proof(240n,yes,no,{==}),
        sound_schedule(rest,layers_tail,layout_tail,Equal.cong(Nat,Nat,A.predecessor,1n+x,1n+y,length)))

def layers_count(plan: Frontier.Plan) -> Nat:
  Frontier.Plan{layers,_} = plan
  List.length(&2,+List<Game.Shape>,layers)

def sound_plan(+prefix: +List<Bool>,plan: Frontier.Plan,+layout: Words.Layout(),count: {10n == layers_count(plan) : Nat}) ->
  Laws.Found(Upper.masks(10n,prefix),layout,Choice.selected(Words.prefix_schedule(prefix,plan),Upper.head_options(Words.prefix_schedule(prefix,plan)),layout)):
  Frontier.Plan{+layers,_} = plan
  +fixed = Upper.masks(10n,prefix)
  sound_schedule(fixed,layers,layout,Equal.trans(Nat,List.length(&2,Count.Fixed,fixed),10n,List.length(&2,+List<Game.Shape>,layers),
    Width.masks_length(10n,prefix),count))

def Laws.codec_roof_prefix_selected_word_admitted(prefix,layout):
  sound_plan(prefix,Frontier.compile(),layout,{==})

def traced(+fixed: +List<Count.Fixed>,+layout: Words.Layout(),result: Maybe<&2,Upper.Cursor>,
  known: {Laws.admitted(fixed,layout) == True{} : Bool}) -> Laws.Traced(fixed,layout,result):
  match result:
    case None{}: Unit{}
    case Some{_}: known

def resolved_admitted(+fixed: +List<Count.Fixed>,+layout: Words.Layout(),+stages: +List<Upper.Stage>,
  +cursor: Upper.Cursor,selected: Maybe<&2,+List<Upper.Byte>>,known: Laws.Found(fixed,layout,selected)) ->
  Laws.Traced(fixed,layout,Choice.resolved(stages,cursor,selected)):
  match selected:
    case None{}: Unit{}
    case Some{word}: traced(fixed,layout,Choice.run(stages,word,cursor),known)

def Laws.codec_roof_prefix_trace_admitted(prefix,layout):
  +plan = Frontier.compile()
  +stages = Words.prefix_schedule(prefix,plan)
  +opts = Upper.head_options(stages)
  +fixed = Upper.masks(10n,prefix)
  +cursor = Upper.initial()
  +found = Choice.chosen(prefix,layout)
  +first = Trace.follow(stages,opts,cursor,layout)
  +resolved = Choice.resolved(stages,cursor,found)
  %Equal.sym(Maybe<&2,Upper.Cursor>,first,resolved,Choice.codec_roof_upper_trace_selected_word(stages,opts,cursor,layout)) :
    Laws.Traced(fixed,layout,_)
  resolved_admitted(fixed,layout,stages,cursor,found,Laws.codec_roof_prefix_selected_word_admitted(prefix,layout))

def range_impossible(+code: Nat,+limit: Nat,low: {Nat.is_lt(code,limit) == True{} : Bool},
  high: {Nat.is_le(limit,code) == True{} : Bool}) -> Empty:
  match code limit:
    case 0n 0n: A.false_true(low)
    case 0n 1n+k: A.false_true(high)
    case 1n+k 0n: A.false_true(low)
    case 1n+k 1n+n: range_impossible(k,n,low,high)

def too_short(+column: U32,short: {Nat.is_lt(Game.height(column),17n) == True{} : Bool},
  known: {Nat.is_le(16n,U32.to_nat(U32.shrn(column,12n))) == True{} : Bool}) -> Empty:
  +height = Game.height(column)
  +upper = U32.shrn(column,12n)
  +upper_height = Game.height(upper)
  +offset = Nat.sub(height,12n)
  +code = U32.to_nat(upper)
  +le = A.lt_succ_le(height,17n,short)
  +fits = Range.remaining_fits(height,12n,4n,le)
  +have = A.le_left(offset,upper_height,4n,Equal.sym(Nat,upper_height,offset,Height.shrn(12n,column)),fits)
  +tiny = Equal.trans(Bool,Nat.is_lt(code,16n),Nat.is_le(upper_height,4n),True{},
    Equal.sym(Bool,Nat.is_le(upper_height,4n),Nat.is_lt(code,16n),Range.column_limit(upper,4n)),have)
  range_impossible(code,16n,tiny,known)

def tall_column(+column: U32,cut: A.RowCut(Game.height(column),17n),
  known: {Upper.byte_range(U32.shrn(column,12n)) == True{} : Bool}) ->
  {Nat.is_le(17n,Game.height(column)) == True{} : Bool}:
  match cut:
    case Inr{tall}: tall
    case Inl{short}:
      +code = U32.to_nat(U32.shrn(column,12n))
      Empty.absurd({Nat.is_le(17n,Game.height(column)) == True{} : Bool},
        too_short(column,short,Eq.and_left(Nat.is_le(16n,code),Nat.is_lt(code,256n),known)))

def Laws.codec_roof_upper_codes_imply_tall(columns,bounds):
  match columns:
    case Nil{}: Unit{}
    case Con{+head,+rest}:
      +range = Upper.byte_range(U32.shrn(head,12n))
      +tail = Upper.tall_bytes(Upper.shifted_layout(12n,rest))
      (tall_column(head,A.cut(Game.height(head),17n),Eq.and_left(range,tail,bounds)),
        Laws.codec_roof_upper_codes_imply_tall(rest,Eq.and_right(range,tail,bounds)))
