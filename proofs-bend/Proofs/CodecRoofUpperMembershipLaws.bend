import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperWordsLaws.bend as Words

# 206. Exact occurrences of complete native upper layouts

def same_word(left: Words.Layout(),right: Words.Layout()) -> Bool:
  match left right:
    case Nil{} Nil{}: True{}
    case Con{a,rest} Con{b,tail}: Bool.and(Nat.is_eq(U32.to_nat(a),U32.to_nat(b)),same_word(rest,tail))
    case _ _: False{}

def copies(+layout: Words.Layout(),words: +List<Words.Layout()>) -> Nat:
  match words:
    case Nil{}: 0n
    case Con{head,tail}: Nat.add(Bool.pick(Nat,same_word(layout,head),1n,0n),copies(layout,tail))

def code(byte: Upper.Byte) -> Nat:
  Upper.Byte{bits,_,_} = byte
  U32.to_nat(bits)

def test(same: Bool,blocked: Bool,descend: Unit -> Nat) -> Nat:
  match same blocked:
    case True{} False{}: descend(Unit{})
    case _ _: 0n

def tally(+stages: +List<Upper.Stage>,choices: +List<Upper.Byte>,+cursor: Upper.Cursor,+query: Raw.Query,+layout: Words.Layout()) -> Nat:
  match stages choices layout:
    case Nil{} _ Nil{}: Raw.leaf(query,cursor)
    case Nil{} _ Con{_,_}: 0n
    case Con{_,_} _ Nil{}: 0n
    case Con{_,_} Nil{} Con{_,_}: 0n
    case Con{Upper.Stage{+all,+shapes},+tail} Con{+byte,more} Con{+wanted,+rest}:
      Nat.add(test(Nat.is_eq(U32.to_nat(wanted),code(byte)),Frontier.possible(Upper.window(cursor,byte),shapes),
        _ => tally(tail,Upper.head_options(tail),Upper.join(cursor,byte),query,rest)),
        tally(Con{Upper.Stage{all,shapes},tail},more,cursor,query,Con{wanted,rest}))

def branch(blocked: Bool,descend: Unit -> Bool) -> Bool:
  match blocked:
    case True{}: False{}
    case False{}: descend(Unit{})

def pick(same: Bool,here: Unit -> Bool,other: Unit -> Bool) -> Bool:
  match same:
    case False{}: other(Unit{})
    case True{}: here(Unit{})

def replay(+stages: +List<Upper.Stage>,choices: +List<Upper.Byte>,+cursor: Upper.Cursor,+query: Raw.Query,+layout: Words.Layout()) -> Bool:
  match stages choices layout:
    case Nil{} _ Nil{}: Words.accepts(query,cursor)
    case Nil{} _ Con{_,_}: False{}
    case Con{_,_} _ Nil{}: False{}
    case Con{_,_} Nil{} Con{_,_}: False{}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{+byte,more} Con{+wanted,+rest}:
      pick(Nat.is_eq(U32.to_nat(wanted),code(byte)),
        _ => branch(Frontier.possible(Upper.window(cursor,byte),shapes),
          _ => replay(tail,Upper.head_options(tail),Upper.join(cursor,byte),query,rest)),
        _ => replay(Con{Upper.Stage{all,shapes},tail},more,cursor,query,Con{wanted,rest}))

def Unique(stages: +List<Upper.Stage>,choices: +List<Upper.Byte>,layout: Words.Layout()) -> Data:
  match stages layout:
    case Con{_,+tail} Con{first,rest}:
      Sigma<&2,&2,{Nat.is_le(Options.copies(U32.to_nat(first),choices),1n) == True{} : Bool},_ =>
        Unique(tail,Upper.head_options(tail),rest)>
    case _ _: Unit

# Guarantees: a layout's exact occurrence count equals the traversal restricted to its physical byte at each stage.
# Why it matters: other byte choices cannot produce an alias of the proposed layout.
law codec_roof_upper_word_occurrences:
  for +stages: +List<Upper.Stage>
  for +choices: +List<Upper.Byte>
  for +cursor: Upper.Cursor
  for +query: Raw.Query
  for +layout: Words.Layout()
  {copies(layout,Words.enumerate(stages,choices,cursor,query)) == tally(stages,choices,cursor,query,layout) : Nat}

# Guarantees: in the prefix-derived upper word list, a complete layout occurs once exactly when single-path replay accepts it for the observed bucket.
# Why it matters: each qualifying physical upper layout contributes one unit to the histogram.
law codec_roof_prefix_upper_word_once:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +read: U32
  for +plan: Frontier.Plan
  for +layout: Words.Layout()
  {copies(layout,Words.from_prefix(prefix,cap,read,plan)) ==
    Bool.pick(Nat,replay(Words.prefix_schedule(prefix,plan),Upper.head_options(Words.prefix_schedule(prefix,plan)),Upper.initial(),
      Words.prefix_query(cap,read,plan),layout),1n,0n) : Nat}

# Guarantees: the word occurrence test compares actual physical byte layouts faithfully.
# Why it matters: different column bits cannot be counted as an occurrence of the target layout.
law codec_roof_upper_word_equality_sound:
  for +left: Words.Layout()
  for +right: Words.Layout()
  for +observed: {same_word(left,right) == True{} : Bool}
  {left == right : Words.Layout()}

# Guarantees: each physical word matches itself in the occurrence test.
# Why it matters: an accepted replay contributes to the actual target word.
law codec_roof_upper_word_equality_self:
  for +layout: Words.Layout()
  {same_word(layout,layout) == True{} : Bool}
