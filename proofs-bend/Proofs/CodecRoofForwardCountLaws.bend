import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofForwardModel.bend as Model

# 151. Forward reference count of all raw upper words

def cap(query: Raw.Query) -> Nat:
  Raw.Query{_,_,limit,_} = query
  limit

def amount(+schedule: +List<Upper.Stage>,states: +List<Upper.Cursor>,+query: Raw.Query) -> Nat:
  match states:
    case Nil{}: 0n
    case Con{head,tail}:
      Nat.add(Raw.recurrence(schedule,Upper.head_options(schedule),head,query),amount(schedule,tail,query))

# Guarantees: a raw cursor over the hole cap has zero accepting continuations.
# Why it matters: the native coefficient shift can drop an over-cap contribution immediately.
law codec_roof_over_cap_has_no_completions:
  for +schedule: +List<Upper.Stage>
  for +options: +List<Upper.Byte>
  for +cursor: Upper.Cursor
  for +query: Raw.Query
  for +spent: {Nat.is_le(Model.holes(cursor),cap(query)) == False{} : Bool}
  {Raw.recurrence(schedule,options,cursor,query) == 0n : Nat}

# Guarantees: advancing raw cursors by one column and dropping over-cap states preserves their total number of accepting continuations.
# Why it matters: the forward recurrence, like the native scheduler, consumes each column once and retains multiplicity.
law codec_roof_forward_step_count_exact:
  for +states: +List<Upper.Cursor>
  for +stage: Upper.Stage
  for +suffix: +List<Upper.Stage>
  for +query: Raw.Query
  {amount(Con{stage,suffix},states,query) == amount(suffix,Model.advance(Model.Physical{},states,stage,cap(query)),query) : Nat}

# Guarantees: the number of accepting continuations equals the terminal count of the forward enumeration.
# Why it matters: each forward layer can be compared with the corresponding weighted native layer.
law codec_roof_forward_word_count_exact:
  for +schedule: +List<Upper.Stage>
  for +states: +List<Upper.Cursor>
  for +query: Raw.Query
  {amount(schedule,states,query) == amount([],Model.forward(Model.Physical{},schedule,states,cap(query)),query) : Nat}

# Guarantees: the raw native histogram agrees with the forward terminal count from the initial cursor.
# Why it matters: a compressed column-by-column recurrence can use this terminal sum as its reference.
law codec_roof_forward_histogram_exact:
  for +schedule: +List<Upper.Stage>
  for +query: Raw.Query
  for +scope: {Nat.is_le(Raw.depth(query),31n) == True{} : Bool}
  Raw.Ready(query,amount([],Model.forward(Model.Physical{},schedule,[Upper.initial()],cap(query)),query),
    Raw.run(query,schedule,Upper.head_options(schedule),Upper.initial(),Array.new(Nat,Raw.depth(query),0n)))
