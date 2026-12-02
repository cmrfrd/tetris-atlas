import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Range
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofCorrectionGuardsLaws.bend as Guards
import ./CodecRoofCorrectionLaws.bend as Receipt
import ./CodecRoofRecursiveCorrectionLaws.bend as Recursive
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row

# 436. Range row correction from its scanned leaves

def known(+query: Range.Query) -> Bound.Restriction:
  Range.Query{row,_ ,_} = query
  Bound.row_known(row)

def items_with(query: Range.Query,plan: Frontier.Plan) -> +List<Row.Entry>:
  match query plan:
    case Range.Query{Bound.RowQuery{_,+fixed,cap,_},column,limit} Frontier.Plan{shapes,border}:
      Relaxed.from_stages(Relaxed.Query{Assembly.assembled_model(12n,10n,fixed),cap,border},
        Upper.stages(Range.narrow(column,limit,Upper.columns(fixed)),shapes))

def items(+query: Range.Query) -> +List<Row.Entry>:
  items_with(query,Frontier.compile())

# Guarantees: any prefix conflict makes the actual range measurement return exact zero.
# Why it matters: the correction recursion can keep the original prefix-based skip rules for narrowed schedules.
law codec_roof_range_conflicting_measure:
  for +query: Range.Query
  for +ones: U32
  for +zeros: U32
  for +depth: Nat
  for conflict: Guards.Conflict(ones,zeros,known(query))
  {Range.measure(query,Bound.Restriction{ones,zeros},depth) == Upper.Exact{Digits.NumberZero{}} : Upper.Receipt}

# Guarantees: exact canonical leaf receipts suffice for exact canonical range correction at every depth up to seven.
# Why it matters: range row partitioning, skipped branches and arithmetic follow from one fixed population and the shared recursion.
law codec_roof_range_correction_sound:
  for ~quota: Nat
  for ~query: Range.Query
  for ~leaf: Recursive.LeafSound(~Range.Query,~Row.model(~Range.Query,~items),~Range.measure,quota,query)
  for +rows: Nat
  for +ones: U32
  for +zeros: U32
  for +fixed: Nat
  for +enough: {Nat.is_le(1n,quota) == True{} : Bool}
  for +within: {Nat.is_le(rows,7n) == True{} : Bool}
  Receipt.Sound(1n+quota,Row.model(~Range.Query,~items,query,rows,ones,zeros),
    Bound.correct_rows(~Range.Query,~Range.measure,query,1n+quota,rows,known(query),ones,zeros,fixed))
