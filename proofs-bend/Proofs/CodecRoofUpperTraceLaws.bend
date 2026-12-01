import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofUpperLaws.bend as Cursor
import ./CodecRoofUpperMembershipLaws.bend as Members
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperWordsLaws.bend as Words

# 207. Terminal cursor and physical metrics of upper replay

def open_after(blocked: Bool,descend: Unit -> Maybe<&2,Upper.Cursor>) -> Maybe<&2,Upper.Cursor>:
  match blocked:
    case True{}: None{}
    case False{}: descend(Unit{})

def choose(same: Bool,here: Unit -> Maybe<&2,Upper.Cursor>,later: Unit -> Maybe<&2,Upper.Cursor>) -> Maybe<&2,Upper.Cursor>:
  match same:
    case True{}: here(Unit{})
    case False{}: later(Unit{})

def follow(+stages: +List<Upper.Stage>,choices: +List<Upper.Byte>,+cursor: Upper.Cursor,+layout: Words.Layout()) -> Maybe<&2,Upper.Cursor>:
  match stages choices layout:
    case Nil{} _ Nil{}: Some{cursor}
    case Nil{} _ Con{_,_}: None{}
    case Con{_,_} _ Nil{}: None{}
    case Con{_,_} Nil{} Con{_,_}: None{}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{+byte,more} Con{+wanted,+rest}:
      choose(Nat.is_eq(U32.to_nat(wanted),Members.code(byte)),
        _ => open_after(Frontier.possible(Upper.window(cursor,byte),shapes),
          _ => follow(tail,Upper.head_options(tail),Upper.join(cursor,byte),rest)),
        _ => follow(Con{Upper.Stage{all,shapes},tail},more,cursor,Con{wanted,rest}))

def observed(query: Raw.Query,result: Maybe<&2,Upper.Cursor>) -> Bool:
  match result:
    case None{}: False{}
    case Some{cursor}: Words.accepts(query,cursor)

# Guarantees: reading the one terminal cursor reproduces the single-path replay decision, including early failure.
# Why it matters: physical metrics can be verified on the terminal cursor before testing any histogram address.
law codec_roof_upper_trace_replay:
  for +stages: +List<Upper.Stage>
  for +choices: +List<Upper.Byte>
  for +cursor: Upper.Cursor
  for +query: Raw.Query
  for +layout: Words.Layout()
  {Members.replay(stages,choices,cursor,query,layout) == observed(query,follow(stages,choices,cursor,layout)) : Bool}

def measure(layout: Words.Layout(),prior: Options.Metrics) -> Options.Metrics:
  match layout:
    case Nil{}: prior
    case Con{bits,rest}: measure(rest,Options.measure_byte(Upper.Byte{bits,0n,0n},prior))

def Measured(result: Maybe<&2,Upper.Cursor>,+metrics: Options.Metrics) -> Data:
  match result:
    case None{}: Unit
    case Some{+cursor}: Sigma<&2,&2,Options.Labeled(cursor,metrics),_ => {Nat.is_le(Cursor.spent(cursor),70n) == True{} : Bool}>

# Guarantees: every successful trace from a native prefix has the hole count and parity of its raw physical layout, with a geometric bound of seventy holes.
# Why it matters: the terminal cursor can address the same hole/parity bin as the physical layout without aliasing.
law codec_roof_prefix_upper_trace_metrics:
  for +prefix: +List<Bool>
  for +plan: Frontier.Plan
  for +layout: Words.Layout()
  Measured(follow(Words.prefix_schedule(prefix,plan),Upper.head_options(Words.prefix_schedule(prefix,plan)),Upper.initial(),layout),
    measure(layout,Options.Metrics{0n,0n}))
