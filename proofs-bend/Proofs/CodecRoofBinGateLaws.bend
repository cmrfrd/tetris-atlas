import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofTraceRollLaws.bend as Roll
import ./CodecRoofUpperMembershipLaws.bend as Members
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperPhysicalBinLaws.bend as Physical
import ./CodecRoofUpperTraceLaws.bend as Trace
import ./CodecRoofUpperWordsLaws.bend as Words
import ./ParityResidue.bend as Residue

# 223. Physical gates of the reserved upper word bin

type Masks is Data:
  Masks{common: U32,occupied: U32}

def advance(+bits: U32,masks: Masks) -> Masks:
  Masks{common,occupied} = masks
  Masks{U32.and(common,bits),U32.or(occupied,bits)}

def scan(layout: Words.Layout(),masks: Masks) -> Masks:
  match layout:
    case Nil{}: masks
    case Con{head,rest}: scan(rest,advance(head,masks))

def read(cursor: Upper.Cursor) -> Masks:
  Upper.Cursor{_,_,common,occupied,_,_} = cursor
  Masks{common,occupied}

def complete(masks: Masks) -> Bool:
  Masks{common,occupied} = masks
  Bool.and(U32.is_zero(common),U32.is_eq(occupied,255))

def rows(layout: Words.Layout()) -> Bool:
  complete(scan(layout,Masks{255,0}))

def mask_match(result: Maybe<&2,Upper.Cursor>,+masks: Masks) -> Data:
  match result:
    case None{}: Unit
    case Some{cursor}: {read(cursor) == masks : Masks}

def accepted(bin: Bin.Bin,metrics: Options.Metrics,rows: Bool,geometry: Bool) -> Nat:
  Bin.Bin{cap,_,wanted,odd} = bin
  Options.Metrics{+holes,cells} = metrics
  Bin.indicator(Bool.and(geometry,Bool.and(rows,Nat.is_le(holes,cap))),Nat.is_eq(holes,wanted),odd,Residue.bit(cells))

def geometry(border: Frontier.Border,result: Maybe<&2,Upper.Cursor>) -> Bool:
  Roll.ceiling_pass(Roll.wall(border,result))

# Guarantees: a successful native replay has exactly the row intersection and union of its raw requested codes.
# Why it matters: a histogram word can be characterized by physical row constraints without reading or reconstructing a cursor.
law codec_roof_upper_trace_row_masks:
  for +prefix: +List<Bool>
  for +plan: Frontier.Plan
  for +layout: Words.Layout()
  mask_match(Physical.trace(prefix,plan,layout),scan(layout,Masks{255,0}))

# Guarantees: a reserved histogram bin contains a physical layout once exactly when its row mask, hole cap, hole/parity label and roof geometry pass.
# Why it matters: the upper bin's count can be combined with lower-row completions and the full-board exclusion law.
law codec_roof_upper_bin_physical_gates:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +holes: Nat
  for +odd: Bool
  for +plan: Frontier.Plan
  for +layout: Words.Layout()
  for +geometric: {Nat.is_le(holes,70n) == True{} : Bool}
  for +capped: {Nat.is_le(holes,cap) == True{} : Bool}
  {Members.copies(layout,Words.from_prefix(prefix,cap,U32.from_nat(Bucket.slot(holes,odd)),plan)) ==
    accepted(Physical.bin(cap,holes,odd,plan),Trace.measure(layout,Options.Metrics{0n,0n}),rows(layout),
      geometry(Bin.border(Physical.bin(cap,holes,odd,plan)),Physical.trace(prefix,plan,layout))) : Nat}
