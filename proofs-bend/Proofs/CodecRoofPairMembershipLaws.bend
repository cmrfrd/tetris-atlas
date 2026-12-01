import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofBinGateLaws.bend as Gate
import ./CodecRoofBoardPairsLaws.bend as Pairs
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperPhysicalBinLaws.bend as Physical
import ./CodecRoofUpperTraceLaws.bend as Trace
import ./CodecRoofUpperWordsLaws.bend as Words
import ./CodecRoofWeightedPolynomialLaws.bend as Join
import ./ParityResidue.bend as Residue

# 228. Exact membership in the complete roof prefix pair list

def pair(target: Sweep.Target,top: Words.Layout()) -> Pairs.BandPair:
  Sweep.Target{layout,_} = target
  Pairs.BandPair{layout,top}

def population(target: Sweep.Target) -> Maybe<&2,Nat>:
  Sweep.Target{_,total} = target
  total

def metrics(top: Words.Layout()) -> Options.Metrics:
  Trace.measure(top,Options.Metrics{0n,0n})

def holes(metrics: Options.Metrics) -> Nat:
  Options.Metrics{count,_} = metrics
  count

def parity(metrics: Options.Metrics) -> Bool:
  Options.Metrics{_,cells} = metrics
  Residue.bit(cells)

def geometry(+prefix: +List<Bool>,top: Words.Layout()) -> Bool:
  +plan = Frontier.compile()
  Gate.geometry(Bin.border(Physical.bin(0n,0n,False{},plan)),Physical.trace(prefix,plan,top))

def upper_pass(+cap: Nat,holes: Nat,rows: Bool,geometry: Bool) -> Bool:
  Bool.and(geometry,Bool.and(rows,Nat.is_le(holes,cap)))

def lower_pass(+area: Nat,+cap: Nat,+modulus: Nat,+holes: Nat,+odd: Bool,pop: Maybe<&2,Nat>) -> Bool:
  match pop:
    case None{}: False{}
    case Some{count}: Budget.accepts(area,holes,count,Terms.parity(odd),cap,modulus)

def expected(+area: Nat,+cap: Nat,+modulus: Nat,+top: Words.Layout(),target: Sweep.Target,geometry: Bool) -> Nat:
  +m = metrics(top)
  +h = holes(m)
  +upper = upper_pass(cap,h,Gate.rows(top),geometry)
  +lower = lower_pass(area,cap,modulus,h,parity(m),population(target))
  Board.size(Bool.and(Nat.is_le(h,Terms.max_holes(cap)),Bool.and(upper,lower)))

# Guarantees: across every reserved label, a proposed physical pair occurs once exactly when its upper trace and row gates, label bounds and inspected lower budget pass.
# Why it matters: the explicit weighted prefix count has no duplicate pair from different hole counts or parity labels.
law codec_roof_physical_pair_occurrences:
  for +prefix: +List<Bool>
  for +top: Words.Layout()
  for +rows: Nat
  for +width: Nat
  for +fixed: +List<Count.Fixed>
  for +words: Sweep.Rows(rows,fixed)
  for +cap: Nat
  {Pairs.copies(pair(Sweep.inspected(rows,1n+Join.area(rows,width),width,fixed,words),top),Pairs.all_pairs(prefix,rows,width,cap,fixed)) ==
    expected(Join.area(rows,width),cap,Join.modulus(width),top,Sweep.inspected(rows,1n+Join.area(rows,width),width,fixed,words),geometry(prefix,top)) : Nat}
