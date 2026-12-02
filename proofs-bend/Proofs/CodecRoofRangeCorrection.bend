import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Range
import ./Arithmetic.bend as A
import ./CodecRoofCorrectionGuards.bend as GuardsProof
import ./CodecRoofCorrectionGuardsLaws.bend as Guards
import ./CodecRoofCorrectionLaws.bend as Receipt
import ./CodecRoofRangeCorrectionLaws.bend as Laws
import ./CodecRoofRangeMasks.bend as MaskProof
import ./CodecRoofRangeMasksLaws.bend as Masks
import ./CodecRoofRecursiveCorrection.bend as RecursiveProof
import ./CodecRoofRecursiveCorrectionLaws.bend as Recursive
import ./CodecRoofRowPartition.bend as PartitionProof
import ./CodecRoofRowPartitionLaws.bend as Row

def restricted_absent(+fixed: +List<Count.Fixed>,+column: Nat,+limit: Nat,+ones: U32,+zeros: U32,
  conflict: Guards.Conflict(ones,zeros,Bound.known_rows(fixed,0,0))) ->
  {Masks.available(Range.narrow(column,limit,Bound.columns(fixed,ones,zeros))) == False{} : Bool}:
  +schedule = Bound.columns(fixed,ones,zeros)
  GuardsProof.no_schedule(Masks.available(Range.narrow(column,limit,schedule)),
    admitted => GuardsProof.contradiction(ones,zeros,Bound.known_rows(fixed,0,0),conflict,
      Guards.codec_roof_forced_options_compatible(fixed,ones,zeros,Masks.codec_roof_range_availability(column,limit,schedule,admitted))))

def Laws.codec_roof_range_conflicting_measure(query,ones,zeros,depth,conflict):
  match query:
    case Range.Query{Bound.RowQuery{+key,+fixed,+cap,+fuel},+column,+limit}:
      +schedule = Range.narrow(column,limit,Bound.columns(fixed,ones,zeros))
      Equal.cong(Bool,Upper.Receipt,
        allowed => Bound.result(Bound.scan_with(~Merge.scan_charged,allowed,key,fixed,schedule,depth,cap,fuel)),
        Masks.available(schedule),False{},restricted_absent(fixed,column,limit,ones,zeros,conflict))

def model_void(~quota: Nat,~query: Range.Query,
  ~leaf: Recursive.LeafSound(~Range.Query,~Row.model(~Range.Query,~Laws.items),~Range.measure,quota,query),
  rows: Nat,+ones: U32,+zeros: U32,+within: {Nat.is_le(rows,7n) == True{} : Bool},
  conflict: Guards.Conflict(ones,zeros,Laws.known(query))) ->
  {Row.model(~Range.Query,~Laws.items,query,rows,ones,zeros) == 0n : Nat}:
  match rows:
    case 0n:
      +base : Nat = 1n+quota
      +count = Row.model(~Range.Query,~Laws.items,query,0n,ones,zeros)
      +depth = Bound.depth_for(0n)
      +receipt = Range.measure(query,Bound.Restriction{ones,zeros},depth)
      +zero : Upper.Receipt = Upper.Exact{Digits.NumberZero{}}
      GuardsProof.zero_count(base,count,RecursiveProof.sound_result(base,count,zero,receipt,
        Equal.sym(Upper.Receipt,receipt,zero,Laws.codec_roof_range_conflicting_measure(query,ones,zeros,depth,conflict)),leaf(ones,zeros,0n)))
    case 1n++k:
      +bit = U32.shln(1,k)
      +whole = Row.model(~Range.Query,~Laws.items,query,k,ones,zeros)
      +kept = Row.model(~Range.Query,~Laws.items,query,1n+k,ones,zeros)
      +lost = Nat.add(Row.model(~Range.Query,~Laws.items,query,k,ones,U32.or(zeros,bit)),
        Row.model(~Range.Query,~Laws.items,query,k,U32.or(ones,bit),zeros))
      GuardsProof.absent_count(kept,whole,lost,Row.codec_roof_physical_row_partition(~Range.Query,~Laws.items)(query,k,ones,zeros,within),
        model_void(~quota,~query,~leaf,k,ones,zeros,A.le_step(k,6n,within),conflict))

def Laws.codec_roof_range_correction_sound(quota,query,leaf,rows,ones,zeros,fixed,enough,within):
  Recursive.codec_roof_recursive_correction_sound(~Range.Query,~Range.measure,~Row.model(~Range.Query,~Laws.items),~Laws.known,
    ~Row.codec_roof_physical_row_partition(~Range.Query,~Laws.items),~quota,~query,
    ~(row => required => forbidden => fits => closed =>
      model_void(~quota,~query,~leaf,row,required,U32.or(forbidden,U32.shln(1,row)),A.le_step(row,6n,fits),
        GuardsProof.force_empty(required,forbidden,row,Laws.known(query),closed))),
    ~(row => required => forbidden => fits => closed =>
      model_void(~quota,~query,~leaf,row,U32.or(required,U32.shln(1,row)),forbidden,A.le_step(row,6n,fits),
        GuardsProof.force_full(required,forbidden,row,Laws.known(query),closed))),
    ~leaf,rows,ones,zeros,fixed,enough,within)
