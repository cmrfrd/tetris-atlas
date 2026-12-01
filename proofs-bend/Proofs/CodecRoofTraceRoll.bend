import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofTraceChoice.bend as ChoiceProof
import ./CodecRoofTraceChoiceLaws.bend as Choice
import ./CodecRoofUpperLaws.bend as Cursor
import ./CodecRoofUpperTraceLaws.bend as Trace
import ./CodecRoofTraceRollLaws.bend as Laws

def odd_length(+n: Nat,same: {0n == 1n+n : Nat}) -> Empty:
  A.false_true(Equal.cong(Nat,Bool,k => Nat.is_lt(0n,k),0n,1n+n,same))

def wall_initial(+left: U32,+border: Frontier.Border,cursor: Upper.Cursor) ->
  {Laws.wall(border,Some{cursor}) == Trace.open_after(Frontier.wall(Laws.window(left,cursor),border),_ => Some{cursor}) : Maybe<&2,Upper.Cursor>}:
  match border cursor:
    case Frontier.Border{_,_,_} Upper.Cursor{Upper.Tail{_,_,_},_,_,_,_,_}: {==}

def rolled(+left: U32,byte: Upper.Byte,cursor: Upper.Cursor) ->
  {Frontier.roll(Laws.window(left,cursor),Upper.physical(byte)) ==
    Laws.window(Laws.leading(cursor),Upper.join(cursor,byte)) : Game.Window4}:
  match byte cursor:
    case Upper.Byte{_,_,_} Upper.Cursor{Upper.Tail{_,_,_},_,_,_,_,_}: {==}

def current_window(+left: U32,+byte: Upper.Byte,cursor: Upper.Cursor) ->
  {Frontier.roll(Laws.window(left,cursor),Upper.physical(byte)) == Upper.window(cursor,byte) : Game.Window4}:
  match cursor:
    case Upper.Cursor{Upper.Tail{_,_,_},_,_,_,_,_}: {==}

def front_step(+stages: +List<Upper.Stage>,+word: +List<Upper.Byte>,+cursor: Upper.Cursor,+left: U32,+border: Frontier.Border,
  +byte: Upper.Byte,+shapes: +List<Game.Shape>) ->
  {Frontier.word(Con{Upper.physical(byte),Laws.lanes(word)},Laws.window(left,cursor),Con{shapes,Laws.plans(stages)},border) ==
    List.any.if(_ => Frontier.word(Laws.lanes(word),Laws.window(Laws.leading(cursor),Upper.join(cursor,byte)),Laws.plans(stages),border),
      Frontier.possible(Upper.window(cursor,byte),shapes)) : Bool}:
  +rolling = Frontier.roll(Laws.window(left,cursor),Upper.physical(byte))
  +next = Laws.window(Laws.leading(cursor),Upper.join(cursor,byte))
  +passed = Frontier.possible(Upper.window(cursor,byte),shapes)
  +blocked = Frontier.possible(rolling,shapes)
  +flags = Frontier.word(Laws.lanes(word),rolling,Laws.plans(stages),border)
  +trailing = Frontier.word(Laws.lanes(word),next,Laws.plans(stages),border)
  +equal_flag = Equal.cong(Game.Window4,Bool,w => Frontier.possible(w,shapes),rolling,Upper.window(cursor,byte),current_window(left,byte,cursor))
  +equal_tail = Equal.cong(Game.Window4,Bool,w => Frontier.word(Laws.lanes(word),w,Laws.plans(stages),border),rolling,next,rolled(left,byte,cursor))
  Equal.trans(Bool,List.any.if(_ => flags,blocked),List.any.if(_ => flags,passed),List.any.if(_ => trailing,passed),
    Equal.cong(Bool,Bool,r => List.any.if(_ => flags,r),blocked,passed,equal_flag),
    Equal.cong(Bool,Bool,r => List.any.if(_ => r,passed),flags,trailing,equal_tail))

def extend(blocked: Bool,+border: Frontier.Border,-rest: Unit -> Maybe<&2,Upper.Cursor>,-seen: Unit -> Bool,+finish: Upper.Cursor,
  same: Unit -> {Laws.wall(border,rest(Unit{})) == Trace.open_after(seen(Unit{}),_ => Some{finish}) : Maybe<&2,Upper.Cursor>}) ->
  {Laws.wall(border,Trace.open_after(blocked,rest)) == Trace.open_after(List.any.if(seen,blocked),_ => Some{finish}) : Maybe<&2,Upper.Cursor>}:
  match blocked:
    case True{}: {==}
    case False{}: same(Unit{})

def Laws.codec_roof_chosen_run_rolling_exact(stages,word,cursor,left,border,aligned):
  match stages word:
    case Nil{} Nil{}: wall_initial(left,border,cursor)
    case Nil{} Con{head,rest}:
      Empty.absurd({Laws.wall(border,Choice.run([],Con{head,rest},cursor)) ==
        Trace.open_after(Frontier.word(Laws.lanes(Con{head,rest}),Laws.window(left,cursor),[],border),_ => Some{Cursor.append_word(Con{head,rest},cursor)}) :
        Maybe<&2,Upper.Cursor>},odd_length(List.length(&2,Upper.Byte,rest),
          Equal.sym(Nat,1n+List.length(&2,Upper.Byte,rest),0n,aligned)))
    case Con{head,rest} Nil{}:
      Empty.absurd({Laws.wall(border,Choice.run(Con{head,rest},[],cursor)) ==
        Trace.open_after(Frontier.word([],Laws.window(left,cursor),Laws.plans(Con{head,rest}),border),_ => Some{cursor}) :
        Maybe<&2,Upper.Cursor>},odd_length(List.length(&2,Upper.Stage,rest),aligned))
    case Con{Upper.Stage{+options,+shapes},+tail} Con{+byte,+rest}:
      +stage : +List<Upper.Stage> = Con{Upper.Stage{options,shapes},tail}
      +word : +List<Upper.Byte> = Con{byte,rest}
      +next = Upper.join(cursor,byte)
      +blocked = Frontier.possible(Upper.window(cursor,byte),shapes)
      +first = Laws.leading(cursor)
      +count = List.length(&2,Upper.Byte,rest)
      +remaining = List.length(&2,Upper.Stage,tail)
      +lengths = Equal.cong(Nat,Nat,A.predecessor,1n+count,1n+remaining,aligned)
      +seen = Frontier.word(Laws.lanes(rest),Laws.window(first,next),Laws.plans(tail),border)
      +split = List.any.if(_ => seen,blocked)
      +whole = Frontier.word(Laws.lanes(word),Laws.window(left,cursor),Laws.plans(stage),border)
      +finish = Cursor.append_word(rest,next)
      Equal.trans(Maybe<&2,Upper.Cursor>,Laws.wall(border,Choice.run(stage,word,cursor)),Trace.open_after(split,_ => Some{finish}),
        Trace.open_after(whole,_ => Some{finish}),
        extend(blocked,border,_ => Choice.run(tail,rest,next),_ => seen,finish,
          _ => Laws.codec_roof_chosen_run_rolling_exact(tail,rest,next,first,border,lengths)),
        Equal.cong(Bool,Maybe<&2,Upper.Cursor>,flag => Trace.open_after(flag,_ => Some{finish}),split,whole,
          Equal.sym(Bool,whole,split,front_step(tail,rest,cursor,left,border,byte,shapes))))

def runs_step(byte: Upper.Byte,cursor: Upper.Cursor) ->
  {Laws.runs(Upper.join(cursor,byte)) == Frontier.mark(Laws.runs(cursor),Cells.cell(Upper.physical(byte),19n)) : Frontier.RunState}:
  match byte cursor:
    case Upper.Byte{_,_,_} Upper.Cursor{Upper.Tail{_,_,_},_,_,_,_,_}: {==}

def Laws.codec_roof_chosen_run_ceiling_exact(word,cursor):
  match word:
    case Nil{}: {==}
    case Con{+byte,+rest}:
      +next = Upper.join(cursor,byte)
      +row = Cells.row_bits(Laws.lanes(rest),19n)
      +from = Laws.runs(next)
      +to = Frontier.mark(Laws.runs(cursor),Cells.cell(Upper.physical(byte),19n))
      Equal.trans(Bool,Frontier.separated(Laws.runs(Cursor.append_word(rest,next))),Frontier.ceiling(row,from),Frontier.ceiling(row,to),
        Laws.codec_roof_chosen_run_ceiling_exact(rest,next),
        Equal.cong(Frontier.RunState,Bool,Frontier.ceiling(row),from,to,runs_step(byte,cursor)))

def Laws.codec_roof_chosen_lanes_exact(word):
  match word:
    case Nil{}: {==}
    case Con{Upper.Byte{+bits,_,_},+rest}:
      Equal.cong(+List<U32>,+List<U32>,tail => Con{U32.shln(bits,12n),tail},Laws.lanes(rest),
        Upper.physical_layout(Upper.codes(rest)),Laws.codec_roof_chosen_lanes_exact(rest))
