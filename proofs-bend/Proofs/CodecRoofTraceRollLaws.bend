import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofTraceChoiceLaws.bend as Choice
import ./CodecRoofUpperLaws.bend as Cursor
import ./CodecRoofUpperTraceLaws.bend as Trace

# 218. Rolling placement geometry of a chosen byte word

def plans(stages: +List<Upper.Stage>) -> +List<+List<Game.Shape>>:
  match stages:
    case Nil{}: []
    case Con{Upper.Stage{_,shapes},rest}: Con{shapes,plans(rest)}

def lanes(word: +List<Upper.Byte>) -> +List<U32>:
  match word:
    case Nil{}: []
    case Con{head,rest}: Con{Upper.physical(head),lanes(rest)}

# Guarantees: physical geometry uses exactly the selected codes shifted back to their board rows.
# Why it matters: neither the byte metadata nor the schedule can change the reconstructed physical lanes.
law codec_roof_chosen_lanes_exact:
  for +word: +List<Upper.Byte>
  {lanes(word) == Upper.physical_layout(Upper.codes(word)) : +List<U32>}

def leading(cursor: Upper.Cursor) -> U32:
  Upper.Cursor{Upper.Tail{a,_,_},_,_,_,_,_} = cursor
  a

def window(+left: U32,cursor: Upper.Cursor) -> Game.Window4:
  Upper.Cursor{Upper.Tail{a,b,c},_,_,_,_,_} = cursor
  Game.Window4{left,a,b,c}

def wall(border: Frontier.Border,result: Maybe<&2,Upper.Cursor>) -> Maybe<&2,Upper.Cursor>:
  match result:
    case None{}: None{}
    case Some{+cursor}:
      Upper.Cursor{tail,_,_,_,_,_} = cursor
      Trace.open_after(Upper.at_wall(tail,border),_ => Some{cursor})

# Guarantees: the actual staged geometry run plus its wall test returns the ordinary cursor fold exactly when the canonical rolling scan finds no candidate.
# Why it matters: this checks every finalized placement window and all three padded right-wall windows against the existing roof scan.
law codec_roof_chosen_run_rolling_exact:
  for +stages: +List<Upper.Stage>
  for +word: +List<Upper.Byte>
  for +cursor: Upper.Cursor
  for +left: U32
  for +border: Frontier.Border
  for +aligned: {List.length(&2,Upper.Byte,word) == List.length(&2,Upper.Stage,stages) : Nat}
  {wall(border,Choice.run(stages,word,cursor)) ==
    Trace.open_after(Frontier.word(lanes(word),window(left,cursor),plans(stages),border),_ => Some{Cursor.append_word(word,cursor)}) : Maybe<&2,Upper.Cursor>}

def runs(cursor: Upper.Cursor) -> Frontier.RunState:
  Upper.Cursor{_,state,_,_,_,_} = cursor
  state

def ceiling_pass(result: Maybe<&2,Upper.Cursor>) -> Bool:
  match result:
    case None{}: False{}
    case Some{cursor}: Frontier.separated(runs(cursor))

# Guarantees: the run state in the cursor fold decides exactly whether the chosen word has two occupied runs at its ceiling.
# Why it matters: this uses the same ordered physical row as the executable roof predicate.
law codec_roof_chosen_run_ceiling_exact:
  for +word: +List<Upper.Byte>
  for +cursor: Upper.Cursor
  {Frontier.separated(runs(Cursor.append_word(word,cursor))) ==
    Frontier.ceiling(Cells.row_bits(lanes(word),19n),runs(cursor)) : Bool}
