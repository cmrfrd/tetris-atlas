import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofLayout.bend as Layout
import ./CodecRoofTerminalRows.bend as TerminalProof
import ./CodecRoofTerminalRowsLaws.bend as Terminal
import ./CodecRoofUpperMembershipLaws.bend as Members
import ./CodecRoofUpperOptions.bend as Options
import ./CodecRoofUpperTrace.bend as TraceProof
import ./CodecRoofUpperTraceLaws.bend as Trace
import ./CodecRoofUpperWordsLaws.bend as Words
import ./CodecRoofTraceChoiceLaws.bend as Laws

def no_run(blocked: Bool) -> {Trace.open_after(blocked,_ => None{}) == None{} : Maybe<&2,Upper.Cursor>}:
  match blocked:
    case True{}: {==}
    case False{}: {==}

def stage_shapes(stage: Upper.Stage) -> +List<Game.Shape>:
  Upper.Stage{_,shapes} = stage
  shapes

def prepend_run(+stage: Upper.Stage,+tail: +List<Upper.Stage>,+cursor: Upper.Cursor,+byte: Upper.Byte,
  result: Maybe<&2,+List<Upper.Byte>>) ->
  {Trace.open_after(Frontier.possible(Upper.window(cursor,byte),stage_shapes(stage)),
    _ => Laws.resolved(tail,Upper.join(cursor,byte),result)) ==
    Laws.resolved(Con{stage,tail},cursor,Laws.prepend(byte,result)) : Maybe<&2,Upper.Cursor>}:
  match stage result:
    case Upper.Stage{_,shapes} None{}: no_run(Frontier.possible(Upper.window(cursor,byte),shapes))
    case Upper.Stage{_,_} Some{_}: {==}

def open_equal(blocked: Bool,-a: Unit -> Maybe<&2,Upper.Cursor>,-b: Unit -> Maybe<&2,Upper.Cursor>,
  same: Unit -> {a(Unit{}) == b(Unit{}) : Maybe<&2,Upper.Cursor>}) ->
  {Trace.open_after(blocked,a) == Trace.open_after(blocked,b) : Maybe<&2,Upper.Cursor>}:
  match blocked:
    case True{}: {==}
    case False{}: same(Unit{})

def resolve_choice(hit: Bool,+stage: Upper.Stage,+tail: +List<Upper.Stage>,+cursor: Upper.Cursor,+byte: Upper.Byte,
  -here: Unit -> Maybe<&2,Upper.Cursor>,-later: Unit -> Maybe<&2,Upper.Cursor>,
  first: Unit -> Maybe<&2,+List<Upper.Byte>>,-last: Unit -> Maybe<&2,+List<Upper.Byte>>,
  next_eq: Unit -> {here(Unit{}) == Laws.resolved(tail,Upper.join(cursor,byte),first(Unit{})) : Maybe<&2,Upper.Cursor>},
  later_eq: Unit -> {later(Unit{}) == Laws.resolved(Con{stage,tail},cursor,last(Unit{})) : Maybe<&2,Upper.Cursor>}) ->
  {Trace.choose(hit,_ => Trace.open_after(Frontier.possible(Upper.window(cursor,byte),stage_shapes(stage)),here),later) ==
    Laws.resolved(Con{stage,tail},cursor,Laws.choose(hit,_ => Laws.prepend(byte,first(Unit{})),last)) : Maybe<&2,Upper.Cursor>}:
  match hit:
    case False{}: later_eq(Unit{})
    case True{}:
      +blocked = Frontier.possible(Upper.window(cursor,byte),stage_shapes(stage))
      +selection = first(Unit{})
      +b = Laws.resolved(tail,Upper.join(cursor,byte),selection)
      Equal.trans(Maybe<&2,Upper.Cursor>,Trace.open_after(blocked,here),Trace.open_after(blocked,_ => b),
        Laws.resolved(Con{stage,tail},cursor,Laws.prepend(byte,selection)),
        open_equal(blocked,here,_ => b,next_eq),
        prepend_run(stage,tail,cursor,byte,selection))

def Laws.codec_roof_upper_trace_selected_word(stages,choices,cursor,layout):
  match stages choices layout:
    case Nil{} _ Nil{}: {==}
    case Nil{} _ Con{_,_}: {==}
    case Con{_,_} _ Nil{}: {==}
    case Con{_,_} Nil{} Con{_,_}: {==}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{+byte,+more} Con{+wanted,+rest}:
      +stage : Upper.Stage = Upper.Stage{all,shapes}
      +same : +List<Upper.Stage> = Con{stage,tail}
      +target : Words.Layout() = Con{wanted,rest}
      +next = Upper.head_options(tail)
      +after = Upper.join(cursor,byte)
      resolve_choice(Nat.is_eq(U32.to_nat(wanted),Members.code(byte)),stage,tail,cursor,byte,
        _ => Trace.follow(tail,next,after,rest),_ => Trace.follow(same,more,cursor,target),
        _ => Laws.selected(tail,next,rest),_ => Laws.selected(same,more,target),
        _ => Laws.codec_roof_upper_trace_selected_word(tail,next,after,rest),
        _ => Laws.codec_roof_upper_trace_selected_word(same,more,cursor,target))

def prepend_codes(+byte: Upper.Byte,+word: +List<Upper.Byte>,+wanted: U32,+layout: Words.Layout(),
  found: {Nat.is_eq(U32.to_nat(wanted),Members.code(byte)) == True{} : Bool},
  codes: {Terminal.codes(word) == layout : Words.Layout()}) ->
  {Terminal.codes(Con{byte,word}) == Con{wanted,layout} : Words.Layout()}:
  match byte:
    case Upper.Byte{+bits,_,_}:
      +value = Options.nat_equal(U32.to_nat(wanted),U32.to_nat(bits),found)
      +same = Layout.native_value_injective(wanted,bits,value)
      +head = Equal.cong(U32,Words.Layout(),v => Con{v,Terminal.codes(word)},bits,wanted,Equal.sym(U32,wanted,bits,same))
      Equal.trans(Words.Layout(),Con{bits,Terminal.codes(word)},Con{wanted,Terminal.codes(word)},Con{wanted,layout},head,
        Equal.cong(Words.Layout(),Words.Layout(),cs => Con{wanted,cs},Terminal.codes(word),layout,codes))

def selected_prepend(+stage: Upper.Stage,+tail: +List<Upper.Stage>,+byte: Upper.Byte,+wanted: U32,+rest: Words.Layout(),
  result: Maybe<&2,+List<Upper.Byte>>,found: {Nat.is_eq(U32.to_nat(wanted),Members.code(byte)) == True{} : Bool},
  prior: Laws.Selection(tail,rest,result)) ->
  Laws.Selection(Con{stage,tail},Con{wanted,rest},Laws.prepend(byte,result)):
  match result:
    case None{}: Unit{}
    case Some{+word}:
      (code,amount) = prior
      +n = List.length(&2,Upper.Byte,word)
      +stages = List.length(&2,Upper.Stage,tail)
      (prepend_codes(byte,word,wanted,rest,found,code),
        Equal.cong(Nat,Nat,v => 1n+v,n,stages,amount))

def selected_branch(hit: Bool,+stage: Upper.Stage,+tail: +List<Upper.Stage>,+byte: Upper.Byte,+wanted: U32,+rest: Words.Layout(),
  first: Unit -> Maybe<&2,+List<Upper.Byte>>,-last: Unit -> Maybe<&2,+List<Upper.Byte>>,
  head: {hit == True{} : Bool} -> {Nat.is_eq(U32.to_nat(wanted),Members.code(byte)) == True{} : Bool},
  left: Unit -> Laws.Selection(tail,rest,first(Unit{})),
  right: Unit -> Laws.Selection(Con{stage,tail},Con{wanted,rest},last(Unit{}))) ->
  Laws.Selection(Con{stage,tail},Con{wanted,rest},Laws.choose(hit,_ => Laws.prepend(byte,first(Unit{})),last)):
  match hit:
    case False{}: right(Unit{})
    case True{}: selected_prepend(stage,tail,byte,wanted,rest,first(Unit{}),head({==}),left(Unit{}))

def Laws.codec_roof_upper_selected_word_shape(stages,choices,layout):
  match stages choices layout:
    case Nil{} _ Nil{}: ({==},{==})
    case Nil{} _ Con{_,_}: Unit{}
    case Con{_,_} _ Nil{}: Unit{}
    case Con{_,_} Nil{} Con{_,_}: Unit{}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{+byte,+more} Con{+wanted,+rest}:
      +stage : Upper.Stage = Upper.Stage{all,shapes}
      +same : +List<Upper.Stage> = Con{stage,tail}
      +target : Words.Layout() = Con{wanted,rest}
      +next = Upper.head_options(tail)
      selected_branch(Nat.is_eq(U32.to_nat(wanted),Members.code(byte)),stage,tail,byte,wanted,rest,
        _ => Laws.selected(tail,next,rest),_ => Laws.selected(same,more,target),eq => eq,
        _ => Laws.codec_roof_upper_selected_word_shape(tail,next,rest),
        _ => Laws.codec_roof_upper_selected_word_shape(same,more,target))
