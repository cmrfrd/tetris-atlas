import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ./CodecArrayAddressLaws.bend as Address
import ./CodecHistogramMaskedLaws.bend as Mask

# 150. Raw upper-word counts at an observed histogram bin

type Query is Data:
  Query{depth: Nat, read: U32, cap: Nat, border: Frontier.Border}

def depth(query: Query) -> Nat:
  Query{depth,_,_,_} = query
  depth

def amount(entry: Array<Nat> & Nat) -> Nat:
  (_,count) = entry
  count

def read_count(+read: U32,table: Array<Nat>) -> Nat:
  amount(Array.get(Nat,table,read))

def Ready(+query: Query,+expected: Nat,table: Array<Nat>) -> Data:
  Query{depth,read,_,_} = query
  Sigma<&2,&2,Address.AtDepth(Nat,depth,table),_ => {read_count(read,table) == expected : Nat}>

def leaf_amount(pass: Bool,+depth: Nat,+write: U32,+read: U32) -> Nat:
  Bool.pick(Nat,Bool.and(pass,Mask.same_address(depth,write,read)),1n,0n)

def leaf(+query: Query,+cursor: Upper.Cursor) -> Nat:
  Query{depth,read,cap,border} = query
  leaf_amount(Upper.terminal(cursor,cap,border),depth,Upper.bucket_of(cursor),read)

def branch(blocked: Bool,descend: Unit -> Nat) -> Nat:
  match blocked:
    case True{}: 0n
    case False{}: descend(Unit{})

def recurrence(+schedule: +List<Upper.Stage>,options: +List<Upper.Byte>,+cursor: Upper.Cursor,+query: Query) -> Nat:
  match schedule options:
    case Nil{} _: leaf(query,cursor)
    case Con{_,_} Nil{}: 0n
    case Con{Upper.Stage{+all,+shapes},+tail} Con{+head,rest}:
      Nat.add(branch(Frontier.possible(Upper.window(cursor,head),shapes),
        _ => recurrence(tail,Upper.head_options(tail),Upper.join(cursor,head),query)),
        recurrence(Con{Upper.Stage{all,shapes},tail},rest,cursor,query))

def run(+query: Query,schedule: +List<Upper.Stage>,options: +List<Upper.Byte>,cursor: Upper.Cursor,table: Array<Nat>) -> Array<Nat>:
  Query{_,_,cap,border} = query
  Upper.count_words(schedule,options,cursor,cap,border,table)

# Guarantees: the direct native enumeration increments the observed histogram bin by exactly the raw byte-word recurrence.
# Why it matters: counting and filtering may be expressed independently of the enumeration's affine array updates.
law codec_roof_raw_word_count_exact:
  for +schedule: +List<Upper.Stage>
  for +options: +List<Upper.Byte>
  for +cursor: Upper.Cursor
  for +query: Query
  for +initial: Nat
  for table: Array<Nat>
  for +scope: {Nat.is_le(depth(query),31n) == True{} : Bool}
  for known: Ready(query,initial,table)
  Ready(query,Nat.add(initial,recurrence(schedule,options,cursor,query)),run(query,schedule,options,cursor,table))

# Guarantees: a fresh native histogram records exactly the recurrence count from the initial raw cursor.
# Why it matters: the reference enumeration carries zero prior count and charges one unit for each accepted continuation in the observed bin.
law codec_roof_raw_histogram_exact:
  for +schedule: +List<Upper.Stage>
  for +query: Query
  for +scope: {Nat.is_le(depth(query),31n) == True{} : Bool}
  Ready(query,recurrence(schedule,Upper.head_options(schedule),Upper.initial(),query),
    run(query,schedule,Upper.head_options(schedule),Upper.initial(),Array.new(Nat,depth(query),0n)))
