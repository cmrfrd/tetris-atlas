import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofTerminalRowsLaws.bend as Terminal
import ./CodecRoofUpperMembershipLaws.bend as Members
import ./CodecRoofUpperTraceLaws.bend as Trace
import ./CodecRoofUpperWordsLaws.bend as Words

# 217. Chosen bytes and the exact upper replay path

def prepend(byte: Upper.Byte,result: Maybe<&2,+List<Upper.Byte>>) -> Maybe<&2,+List<Upper.Byte>>:
  match result:
    case None{}: None{}
    case Some{word}: Some{Con{byte,word}}

def choose(hit: Bool,yes: Unit -> Maybe<&2,+List<Upper.Byte>>,no: Unit -> Maybe<&2,+List<Upper.Byte>>) -> Maybe<&2,+List<Upper.Byte>>:
  match hit:
    case True{}: yes(Unit{})
    case False{}: no(Unit{})

def selected(+stages: +List<Upper.Stage>,choices: +List<Upper.Byte>,+layout: Words.Layout()) -> Maybe<&2,+List<Upper.Byte>>:
  match stages choices layout:
    case Nil{} _ Nil{}: Some{[]}
    case Nil{} _ Con{_,_}: None{}
    case Con{_,_} _ Nil{}: None{}
    case Con{_,_} Nil{} Con{_,_}: None{}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{+byte,more} Con{+wanted,+rest}:
      choose(Nat.is_eq(U32.to_nat(wanted),Members.code(byte)),
        _ => prepend(byte,selected(tail,Upper.head_options(tail),rest)),
        _ => selected(Con{Upper.Stage{all,shapes},tail},more,Con{wanted,rest}))

def chosen(+prefix: +List<Bool>,+layout: Words.Layout()) -> Maybe<&2,+List<Upper.Byte>>:
  +stages = Words.prefix_schedule(prefix,Frontier.compile())
  selected(stages,Upper.head_options(stages),layout)

def run(+stages: +List<Upper.Stage>,word: +List<Upper.Byte>,+cursor: Upper.Cursor) -> Maybe<&2,Upper.Cursor>:
  match stages word:
    case Nil{} Nil{}: Some{cursor}
    case Con{Upper.Stage{_,shapes},tail} Con{+byte,rest}:
      Trace.open_after(Frontier.possible(Upper.window(cursor,byte),shapes),_ => run(tail,rest,Upper.join(cursor,byte)))
    case _ _: None{}

def resolved(+stages: +List<Upper.Stage>,+cursor: Upper.Cursor,result: Maybe<&2,+List<Upper.Byte>>) -> Maybe<&2,Upper.Cursor>:
  match result:
    case None{}: None{}
    case Some{word}: run(stages,word,cursor)

# Guarantees: the actual trace is the independent geometry run of the selected byte word, or failure when a byte is unavailable.
# Why it matters: compiled geometry can be compared with the canonical placement scan without reasoning about every option-list lookup.
law codec_roof_upper_trace_selected_word:
  for +stages: +List<Upper.Stage>
  for +choices: +List<Upper.Byte>
  for +cursor: Upper.Cursor
  for +layout: Words.Layout()
  {Trace.follow(stages,choices,cursor,layout) == resolved(stages,cursor,selected(stages,choices,layout)) : Maybe<&2,Upper.Cursor>}

def Selection(+stages: +List<Upper.Stage>,+layout: Words.Layout(),result: Maybe<&2,+List<Upper.Byte>>) -> Data:
  match result:
    case None{}: Unit
    case Some{+word}: Sigma<&2,&2,{Terminal.codes(word) == layout : +List<U32>},_ =>
      {List.length(&2,Upper.Byte,word) == List.length(&2,Upper.Stage,stages) : Nat}>

# Guarantees: success selects exactly the requested physical bytes, with one byte per stage.
# Why it matters: the independent geometry run covers the entire proposed roof word in its original order.
law codec_roof_upper_selected_word_shape:
  for +stages: +List<Upper.Stage>
  for +choices: +List<Upper.Byte>
  for +layout: Words.Layout()
  Selection(stages,layout,selected(stages,choices,layout))
