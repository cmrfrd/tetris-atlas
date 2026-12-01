import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecPacked.bend as Packed
import ./CodecRoofNativePrefix.bend as Prefix
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecHistogramMaskedLaws.bend as Mask
import ./CodecRoofRawCountLaws.bend as Raw

# 204. Explicit physical upper words behind each native histogram bucket

def Layout() -> Data:
  +List<U32>

def finish(accepted: Bool,physical: Layout()) -> +List<Layout()>:
  match accepted:
    case False{}: []
    case True{}: Con{physical,[]}

def accepts(query: Raw.Query,+cursor: Upper.Cursor) -> Bool:
  Raw.Query{depth,read,cap,border} = query
  Bool.and(Upper.terminal(cursor,cap,border),Mask.same_address(depth,Upper.bucket_of(cursor),read))

def open_branch(blocked: Bool,descend: Unit -> +List<Layout()>) -> +List<Layout()>:
  match blocked:
    case True{}: []
    case False{}: descend(Unit{})

def append_column(byte: Upper.Byte,physical: Layout()) -> Layout():
  Upper.Byte{bits,_,_} = byte
  Con{bits,physical}

# The physical upper columns are accumulated right-to-left. Byte labels
# are used by the cursor and the emitted layout carries the raw masks.
def enumerate(+schedule: +List<Upper.Stage>,options: +List<Upper.Byte>,+cursor: Upper.Cursor,+query: Raw.Query,
  +physical: Layout()) -> +List<Layout()>:
  match schedule options:
    case Nil{} _: finish(accepts(query,cursor),physical)
    case Con{_,_} Nil{}: []
    case Con{Upper.Stage{+all,+shapes},+tail} Con{+head,rest}:
      List.append(&2,Layout(),
        open_branch(Frontier.possible(Upper.window(cursor,head),shapes),
          _ => enumerate(tail,Upper.head_options(tail),Upper.join(cursor,head),query,append_column(head,physical))),
        enumerate(Con{Upper.Stage{all,shapes},tail},rest,cursor,query,physical))

# Guarantees: the raw recurrence counts the actual list of qualifying upper column layouts.
# Why it matters: a histogram count now has a reference enumerable domain of physical words.
law codec_roof_upper_enumeration_length:
  for +schedule: +List<Upper.Stage>
  for +options: +List<Upper.Byte>
  for +cursor: Upper.Cursor
  for +query: Raw.Query
  for +physical: Layout()
  {List.length(&2,Layout(),enumerate(schedule,options,cursor,query,physical)) == Raw.recurrence(schedule,options,cursor,query) : Nat}

# Guarantees: the fresh native histogram equals the number of explicit upper words that qualify for the observed bin.
# Why it matters: the direct native counter can supply actual upper-layout multiplicities to the joint-budget proof.
law codec_roof_upper_histogram_word_list:
  for +schedule: +List<Upper.Stage>
  for +query: Raw.Query
  for +scope: {Nat.is_le(Raw.depth(query),31n) == True{} : Bool}
  Raw.Ready(query,List.length(&2,Layout(),enumerate(schedule,Upper.head_options(schedule),Upper.initial(),query,[])),
    Raw.run(query,schedule,Upper.head_options(schedule),Upper.initial(),Array.new(Nat,Raw.depth(query),0n)))

def prefix_query(+cap: Nat,read: U32,plan: Frontier.Plan) -> Raw.Query:
  Frontier.Plan{_,border} = plan
  Raw.Query{Packed.slot_depth(Upper.spectrum_slots(cap)),read,cap,border}

def prefix_schedule(prefix: +List<Bool>,plan: Frontier.Plan) -> +List<Upper.Stage>:
  Frontier.Plan{layers,_} = plan
  Upper.stages(Upper.columns(Upper.masks(10n,prefix)),layers)

def from_prefix(+prefix: +List<Bool>,+cap: Nat,+read: U32,+plan: Frontier.Plan) -> +List<Layout()>:
  +schedule = prefix_schedule(prefix,plan)
  enumerate(schedule,Upper.head_options(schedule),Upper.initial(),prefix_query(cap,read,plan),[])

# Guarantees: the actual prefix-derived upper reference histogram counts the explicit list of layouts for any observed address.
# Why it matters: the prefix mask compiler, piece-stage schedule, and production reference histogram share the same physical enumeration.
law codec_roof_prefix_upper_histogram_word_list:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +read: U32
  for +plan: Frontier.Plan
  for +scope: {Nat.is_le(Packed.slot_depth(Upper.spectrum_slots(cap)),31n) == True{} : Bool}
  Raw.Ready(prefix_query(cap,read,plan),List.length(&2,Layout(),from_prefix(prefix,cap,read,plan)),Prefix.reference_on(prefix,cap,plan))
