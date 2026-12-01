import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofTraceChoiceLaws.bend as Choice
import ./CodecRoofUpperTraceLaws.bend as Trace
import ./CodecRoofUpperWordsLaws.bend as Words

# 243. Necessary range and prefix gates of upper replay

def admitted(+fixed: +List<Count.Fixed>,+layout: Words.Layout()) -> Bool:
  Bool.and(Upper.tall_bytes(layout),Upper.fits_masks(12n,fixed,layout))

def Found(+fixed: +List<Count.Fixed>,+layout: Words.Layout(),result: Maybe<&2,+List<Upper.Byte>>) -> Data:
  match result:
    case None{}: Unit
    case Some{_}: {admitted(fixed,layout) == True{} : Bool}

# Guarantees: finding an upper word requires every byte to be in range and to match the compiled prefix.
# Why it matters: a board outside the tall-word or prefix domain cannot silently enter the reference population.
law codec_roof_prefix_selected_word_admitted:
  for +prefix: +List<Bool>
  for +layout: Words.Layout()
  Found(Upper.masks(10n,prefix),layout,Choice.chosen(prefix,layout))

def Traced(+fixed: +List<Count.Fixed>,+layout: Words.Layout(),result: Maybe<&2,Upper.Cursor>) -> Data:
  match result:
    case None{}: Unit
    case Some{_}: {admitted(fixed,layout) == True{} : Bool}

# Guarantees: a successful compiled upper trace can only arise from in-range bytes satisfying the upper prefix masks.
# Why it matters: the geometry outcome cannot contribute on a board with an unavailable upper word.
law codec_roof_prefix_trace_admitted:
  for +prefix: +List<Bool>
  for +layout: Words.Layout()
  Traced(Upper.masks(10n,prefix),layout,
    Trace.follow(Words.prefix_schedule(prefix,Frontier.compile()),Upper.head_options(Words.prefix_schedule(prefix,Frontier.compile())),Upper.initial(),layout))

# Guarantees: the lower bound on every shifted byte implies a height of at least seventeen in every original column.
# Why it matters: the production upper-word range is an exact height restriction on playable boards.
law codec_roof_upper_codes_imply_tall:
  for +columns: +List<U32>
  for +bounds: {Upper.tall_bytes(Upper.shifted_layout(12n,columns)) == True{} : Bool}
  Roof.Tall(17n,columns)
