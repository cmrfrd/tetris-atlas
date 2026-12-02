import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofCanonicalWeightLaws.bend as Histogram
import ./CodecRoofCorrectionCount.bend as Count
import ./CodecRoofDot.bend as Dot
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofRangeWordsLaws.bend as Range
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row
import ./CodecRoofStageBudget.bend as Bounds
import ./CodecRoofUpperWordsLaws.bend as Words

# 447. Canonical weights for strict upper-range layouts

type FilteredScan is Data:
  FilteredScan{column: Nat,limit: Nat,scan: Histogram.Scan}

def count(+window: FilteredScan,+holes: Nat,+odd: Bool) -> Nat:
  FilteredScan{column,limit,Histogram.Scan{Histogram.Leaf{_,cap,border,cursor},stages,active}} = window
  List.length(&2,Words.Layout(),Range.select(column,limit,Words.enumerate(stages,active,cursor,Histogram.query(cap,border,holes,odd))))

def lower(+window: FilteredScan,+holes: Nat,+odd: Bool) -> Nat:
  FilteredScan{_,_,scan} = window
  Histogram.scan_weight(scan,holes,odd)

def sum(window: FilteredScan,size: Nat) -> Nat:
  Dot.dot(~FilteredScan,~count,~lower,window,size)

# Guarantees: the row-corrected narrowed schedule counts the surviving physical upper layouts weighted by their original lower completion counts.
# Why it matters: the range uses the same hole budget, parity and lower row rules as the physical full-board population.
law codec_roof_range_readout_exact:
  for +model: Polynomial.Polynomial
  for +cap: Nat
  for +border: Frontier.Border
  for +source: +List<Upper.Stage>
  for +column: Nat
  for +limit: Nat
  for +codes: Count.StageFit(source)
  for fit: Bounds.Fits(0n,source)
  for +bounded: Bounds.StageFit(source)
  {Row.count(7n,0,0,Relaxed.from_stages(Relaxed.Query{model,cap,border},Range.stages(column,limit,source))) ==
    sum(FilteredScan{column,limit,Histogram.Scan{Histogram.Leaf{model,cap,border,Upper.initial()},source,Upper.head_options(source)}},
      1n+Nat.min(70n,cap)) : Nat}
