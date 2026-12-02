import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecRoofUpperRange.bend as Native
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRangeWordsLaws.bend as RangeWords
import ./CodecRoofGridPopulationLaws.bend as Population
import ./CodecRoofPairCarrierLaws.bend as Carrier
import ./CodecRoofRangeCorrectionLaws.bend as Correction
import ./CodecRoofRangeModel.bend as RangeModel
import ./CodecRoofRangePairsLaws.bend as Pairs
import ./CodecRoofRowPartitionLaws.bend as Row

# 449. Strict roof-range cardinality on full physical boards

def Board() -> Data:
  Population.FullGrid(12n,10n)

def admits(+column: Nat,+limit: Nat,board: Board()) -> Bool:
  Pairs.admits(column,limit,Carrier.project(12n,10n,board))

def count(+column: Nat,+limit: Nat,boards: +List<Board()>) -> Nat:
  match boards:
    case Nil{}: 0n
    case Con{head,tail}: Nat.add(Codec.size(admits(column,limit,head)),count(column,limit,tail))

def physical(+prefix: +List<Bool>,+cap: Nat,+column: Nat,+limit: Nat) -> Nat:
  count(column,limit,Population.population(prefix,12n,cap))

# Guarantees: the range's seven-row corrected model counts exactly the existing full-board roof population satisfying the selected upper-byte test.
# Why it matters: the restricted count speaks about actual excluded boards and inherits exact board occurrences from the unfiltered population.
law codec_roof_range_physical_count:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +fuel: Nat
  for +column: Nat
  for +limit: Nat
  {Row.model(~Native.Query,~Correction.items,RangeModel.context(prefix,cap,fuel,column,limit),7n,0,0) ==
    physical(prefix,cap,column,limit) : Nat}

# Guarantees: the physical population test reads exactly the native shifted columns.
# Why it matters: the count uses the same full-board upper-byte cutoff as the codec's range call.
law codec_roof_range_physical_cutoff:
  for +column: Nat
  for +limit: Nat
  for +board: Board()
  {admits(column,limit,board) == RangeWords.admits(column,limit,Upper.shifted_layout(12n,Grid.native_columns(10n,20n,board))) : Bool}
