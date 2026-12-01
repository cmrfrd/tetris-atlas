import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofTraceChoiceLaws.bend as Choice
import ./CodecRoofTraceRollLaws.bend as Roll
import ./CodecRoofUpperTraceLaws.bend as Trace
import ./CodecRoofUpperWordsLaws.bend as Words

# 219. Executable roof exclusion on a compiled upper trace

def roof_trace(+prefix: +List<Bool>,+layout: Words.Layout(),+plan: Frontier.Plan) -> Bool:
  Frontier.Plan{_,border} = plan
  +stages = Words.prefix_schedule(prefix,plan)
  Roll.ceiling_pass(Roll.wall(border,Trace.follow(stages,Upper.head_options(stages),Upper.initial(),layout)))

def chosen(+prefix: +List<Bool>,+layout: Words.Layout()) -> Maybe<&2,+List<Upper.Byte>>:
  +stages = Words.prefix_schedule(prefix,Frontier.compile())
  Choice.selected(stages,Upper.head_options(stages),layout)

def rolling_excluded(+roof: Game.Board,plan: Frontier.Plan) -> Bool:
  Bool.and(Roof.gapped(roof),Bool.not(Frontier.with_plan(roof,plan)))

# Guarantees: when the prefix options select a complete byte word, the compiled trace tests the ceiling and every rolling placement window on the same physical columns.
# Why it matters: the reference histogram and executable rolling scan agree on early window rejections, wall tests and the ceiling state.
law codec_roof_compiled_trace_rolling:
  for +prefix: +List<Bool>
  for +layout: Words.Layout()
  for +word: +List<Upper.Byte>
  for +roof: Game.Board
  for picked: {chosen(prefix,layout) == Some{word} : Maybe<&2,+List<Upper.Byte>>}
  for columns: {Roll.lanes(word) == Cells.columns(roof) : +List<U32>}
  {roof_trace(prefix,layout,Frontier.compile()) == rolling_excluded(roof,Frontier.compile()) : Bool}

# Guarantees: the compiled upper trace agrees with the canonical roof predicate when the layout selects this word and its lanes are the board's columns.
# Why it matters: the histogram's geometry test can be read as the original per-piece placement scan.
law codec_roof_compiled_trace_excludes:
  for +prefix: +List<Bool>
  for +layout: Words.Layout()
  for +word: +List<Upper.Byte>
  for +roof: Game.Board
  for picked: {chosen(prefix,layout) == Some{word} : Maybe<&2,+List<Upper.Byte>>}
  for columns: {Roll.lanes(word) == Cells.columns(roof) : +List<U32>}
  {roof_trace(prefix,layout,Frontier.compile()) == Roof.excluded(roof) : Bool}
