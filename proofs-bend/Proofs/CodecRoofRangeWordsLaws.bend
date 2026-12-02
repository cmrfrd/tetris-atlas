import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Range
import ../Tetris/Game.bend as Game
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofUpperWordsLaws.bend as Words

# 446. Physical upper words under a strict column cutoff

def admits(column: Nat,+limit: Nat,layout: Words.Layout()) -> Bool:
  match column layout:
    case _ Nil{}: True{}
    case 0n Con{bits,_}: Nat.is_lt(U32.to_nat(bits),limit)
    case 1n+k Con{_,rest}: admits(k,limit,rest)

def select(+column: Nat,+limit: Nat,layouts: +List<Words.Layout()>) -> +List<Words.Layout()>:
  match layouts:
    case Nil{}: []
    case Con{+head,rest}: List.filter.put(Words.Layout(),head,select(column,limit,rest),admits(column,limit,head))

def stages(column: Nat,limit: Nat,schedule: +List<Upper.Stage>) -> +List<Upper.Stage>:
  match column schedule:
    case _ Nil{}: []
    case 0n Con{Upper.Stage{choices,shapes},rest}: Con{Upper.Stage{Range.below(limit,choices),shapes},rest}
    case 1n+k Con{head,rest}: Con{head,stages(k,limit,rest)}

def options(column: Nat,limit: Nat,choices: +List<Upper.Byte>) -> +List<Upper.Byte>:
  match column:
    case 0n: Range.below(limit,choices)
    case 1n+_: choices

# Guarantees: filtering upper options preserves exactly the physical layouts whose selected byte meets the strict cutoff, in the same order and with the same multiplicity.
# Why it matters: histogram labels, geometry and other columns stay fixed when restricting the complete upper word list.
law codec_roof_range_upper_words:
  for +column: Nat
  for +limit: Nat
  for +schedule: +List<Upper.Stage>
  for +active: +List<Upper.Byte>
  for +cursor: Upper.Cursor
  for +query: Raw.Query
  {Words.enumerate(stages(column,limit,schedule),options(column,limit,active),cursor,query) ==
    select(column,limit,Words.enumerate(schedule,active,cursor,query)) : +List<Words.Layout()>}

# Guarantees: the runtime column restriction and compilation into stages commute.
# Why it matters: the exact physical word law applies to the actual scheduled byte lists.
law codec_roof_range_compiled_stages:
  for +column: Nat
  for +limit: Nat
  for +choices: +List<+List<Upper.Byte>>
  for +plans: +List<+List<Game.Shape>>
  {Upper.stages(Range.narrow(column,limit,choices),plans) ==
    stages(column,limit,Upper.stages(choices,plans)) : +List<Upper.Stage>}

def layouts(+schedule: +List<Upper.Stage>,cursor: Upper.Cursor,query: Raw.Query) -> +List<Words.Layout()>:
  Words.enumerate(schedule,Upper.head_options(schedule),cursor,query)

# Guarantees: the compiled production option lists enumerate precisely the strict range of the original physical words.
# Why it matters: the filtered list can be weighed using the original histogram's lower-band coefficients.
law codec_roof_range_scheduled_words:
  for +column: Nat
  for +limit: Nat
  for +choices: +List<+List<Upper.Byte>>
  for +plans: +List<+List<Game.Shape>>
  for +cursor: Upper.Cursor
  for +query: Raw.Query
  {layouts(Upper.stages(Range.narrow(column,limit,choices),plans),cursor,query) ==
    select(column,limit,layouts(Upper.stages(choices,plans),cursor,query)) : +List<Words.Layout()>}
