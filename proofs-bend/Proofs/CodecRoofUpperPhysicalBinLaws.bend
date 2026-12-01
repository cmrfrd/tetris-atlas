import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofUpperMembershipLaws.bend as Members
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperTraceLaws.bend as Trace
import ./CodecRoofUpperWordsLaws.bend as Words
import ./CodecRoofTerminalBin.bend as Bin
import ./ParityResidue.bend as Residue

# 208. Physical hole and parity labels of the exact upper word list

def bin(+cap: Nat,+holes: Nat,+odd: Bool,plan: Frontier.Plan) -> Bin.Bin:
  Frontier.Plan{_,border} = plan
  Bin.Bin{cap,border,holes,odd}

def accepted(+bin: Bin.Bin,metrics: Options.Metrics,cursor: Upper.Cursor) -> Nat:
  Bin.Bin{cap,border,wanted,odd} = bin
  Options.Metrics{holes,cells} = metrics
  Bin.indicator(Upper.terminal(cursor,cap,border),Nat.is_eq(holes,wanted),odd,Residue.bit(cells))

def selected(+bin: Bin.Bin,+metrics: Options.Metrics,result: Maybe<&2,Upper.Cursor>) -> Nat:
  match result:
    case None{}: 0n
    case Some{cursor}: accepted(bin,metrics,cursor)

def trace(+prefix: +List<Bool>,+plan: Frontier.Plan,layout: Words.Layout()) -> Maybe<&2,Upper.Cursor>:
  +stages = Words.prefix_schedule(prefix,plan)
  Trace.follow(stages,Upper.head_options(stages),Upper.initial(),layout)

# Guarantees: at a reserved hole/parity address a complete physical upper layout occurs once exactly when replay succeeds, its terminal board is eligible, and its raw column masks have the requested hole total and parity.
# Why it matters: upper histogram membership now uses the physical labels consumed by the whole-board budget.
law codec_roof_prefix_upper_physical_bin_occurrences:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +holes: Nat
  for +odd: Bool
  for +plan: Frontier.Plan
  for +layout: Words.Layout()
  for +geometric: {Nat.is_le(holes,70n) == True{} : Bool}
  for +capped: {Nat.is_le(holes,cap) == True{} : Bool}
  {Members.copies(layout,Words.from_prefix(prefix,cap,U32.from_nat(Bucket.slot(holes,odd)),plan)) ==
    selected(bin(cap,holes,odd,plan),Trace.measure(layout,Options.Metrics{0n,0n}),trace(prefix,plan,layout)) : Nat}
