import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ../Tetris/CodecRoofGroups.bend as Groups
import ./CodecRoofRawCountLaws.bend as Raw

# 151. Forward reference count of all raw upper words

def holes(cursor: Upper.Cursor) -> Nat:
  Upper.Cursor{_,_,_,_,holes,_} = cursor
  holes

def cap(query: Raw.Query) -> Nat:
  Raw.Query{_,_,limit,_} = query
  limit

type Columns is Data:
  Physical{}
  Representatives{count: Nat}

def column(mode: Columns,byte: Upper.Byte) -> U32:
  match mode:
    case Physical{}: Upper.physical(byte)
    case Representatives{count}: Groups.representative_at(count,byte)

def blocked(+limit: Nat,gate: Bool,child: Upper.Cursor) -> Bool:
  Bool.or(gate,Bool.not(Nat.is_le(holes(child),limit)))

def include(blocked: Bool,child: Upper.Cursor,tail: +List<Upper.Cursor>) -> +List<Upper.Cursor>:
  match blocked:
    case True{}: tail
    case False{}: Con{child,tail}

def extend(+mode: Columns,options: +List<Upper.Byte>,+shapes: +List<Game.Shape>,+before: Upper.Cursor,+limit: Nat) -> +List<Upper.Cursor>:
  match options:
    case Nil{}: []
    case Con{+byte,rest}:
      +lane = column(mode,byte)
      +child = Upper.with_column(before,lane,byte)
      +gate = Frontier.possible(Upper.with_window(before,lane),shapes)
      include(blocked(limit,gate,child),child,extend(mode,rest,shapes,before,limit))

def advance(+mode: Columns,states: +List<Upper.Cursor>,+stage: Upper.Stage,+limit: Nat) -> +List<Upper.Cursor>:
  match states stage:
    case Nil{} _: []
    case Con{first,rest} Upper.Stage{+bytes,+shapes}:
      List.append(&2,Upper.Cursor,extend(mode,bytes,shapes,first,limit),advance(mode,rest,stage,limit))

def forward(+mode: Columns,schedule: +List<Upper.Stage>,states: +List<Upper.Cursor>,+limit: Nat) -> +List<Upper.Cursor>:
  match schedule:
    case Nil{}: states
    case Con{stage,rest}: forward(mode,rest,advance(mode,states,stage,limit),limit)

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
  for +spent: {Nat.is_le(holes(cursor),cap(query)) == False{} : Bool}
  {Raw.recurrence(schedule,options,cursor,query) == 0n : Nat}

# Guarantees: advancing raw cursors by one column and dropping over-cap states preserves their total number of accepting continuations.
# Why it matters: the forward recurrence, like the native scheduler, consumes each column once and retains multiplicity.
law codec_roof_forward_step_count_exact:
  for +states: +List<Upper.Cursor>
  for +stage: Upper.Stage
  for +suffix: +List<Upper.Stage>
  for +query: Raw.Query
  {amount(Con{stage,suffix},states,query) == amount(suffix,advance(Physical{},states,stage,cap(query)),query) : Nat}

# Guarantees: the number of accepting continuations equals the terminal count of the forward enumeration.
# Why it matters: each forward layer can be compared with the corresponding weighted native layer.
law codec_roof_forward_word_count_exact:
  for +schedule: +List<Upper.Stage>
  for +states: +List<Upper.Cursor>
  for +query: Raw.Query
  {amount(schedule,states,query) == amount([],forward(Physical{},schedule,states,cap(query)),query) : Nat}

# Guarantees: the raw native histogram agrees with the forward terminal count from the initial cursor.
# Why it matters: a compressed column-by-column recurrence can use this terminal sum as its reference.
law codec_roof_forward_histogram_exact:
  for +schedule: +List<Upper.Stage>
  for +query: Raw.Query
  for +scope: {Nat.is_le(Raw.depth(query),31n) == True{} : Bool}
  Raw.Ready(query,amount([],forward(Physical{},schedule,[Upper.initial()],cap(query)),query),
    Raw.run(query,schedule,Upper.head_options(schedule),Upper.initial(),Array.new(Nat,Raw.depth(query),0n)))
