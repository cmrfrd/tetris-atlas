import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofBoardPairsLaws.bend as Pairs
import ./CodecRoofCanonicalWeightLaws.bend as Histogram
import ./CodecRoofRangeReadoutLaws.bend as Readout
import ./CodecRoofRangeWordsLaws.bend as UpperRange
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofUpperWordsLaws.bend as Words

# 448. Physical upper and lower completion pairs under a range cutoff

def admits(+column: Nat,+limit: Nat,pair: Pairs.BandPair) -> Bool:
  Pairs.BandPair{_,top} = pair
  UpperRange.admits(column,limit,top)

def total(+column: Nat,+limit: Nat,pairs: +List<Pairs.BandPair>) -> Nat:
  match pairs:
    case Nil{}: 0n
    case Con{head,tail}: Nat.add(Codec.size(admits(column,limit,head)),total(column,limit,tail))

def scan(+prefix: +List<Bool>,+cap: Nat,column: Nat,limit: Nat,bins: Assembly.Bins,plan: Frontier.Plan) -> Readout.FilteredScan:
  Frontier.Plan{shapes,border} = plan
  +stages = Upper.stages(Upper.columns(Upper.masks(10n,prefix)),shapes)
  +leaf : Histogram.Leaf = Histogram.Leaf{Assembly.sizes(bins),cap,border,Upper.initial()}
  Readout.FilteredScan{column,limit,Histogram.Scan{leaf,stages,Upper.head_options(stages)}}

def model(+prefix: +List<Bool>,+cap: Nat,+column: Nat,+limit: Nat) -> Nat:
  +bins = Assembly.assemble(12n,10n,121n,Upper.masks(10n,prefix),Assembly.Seed{})
  Readout.sum(scan(prefix,cap,column,limit,bins,Frontier.compile()),1n+Terms.max_holes(cap))

# Guarantees: the range-weighted reference readout equals the number of physical completion pairs passing the same upper cutoff.
# Why it matters: weighting selected upper layouts does not alter, duplicate or drop any eligible lower completion.
law codec_roof_range_pairs_exact:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +column: Nat
  for +limit: Nat
  {total(column,limit,Pairs.all_pairs(prefix,12n,10n,cap,Upper.masks(10n,prefix))) == model(prefix,cap,column,limit) : Nat}
