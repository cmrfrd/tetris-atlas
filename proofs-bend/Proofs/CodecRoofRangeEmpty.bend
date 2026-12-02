import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofRangeEmptyLaws.bend as Laws
import ./CodecRoofRangeMasks.bend as MaskProof
import ./CodecRoofRangeMasksLaws.bend as Masks
import ./CodecRoofRangeModel.bend as Measure
import ./CodecRoofRelaxedEmpty.bend as Empty
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRepresentativeLaws.bend as Rep
import ./CodecRoofRowPartitionLaws.bend as Row
import ./CodecRoofStageBudget.bend as Width

def Laws.codec_roof_range_empty(prefix,ones,zeros,column,limit,cap,depth,fuel,absent):
  +fixed = Upper.masks(10n,prefix)
  +options = Measure.options(prefix,ones,zeros,column,limit)
  +plain = Bound.columns(fixed,ones,zeros)
  +plans = Rep.checks(Frontier.compile())
  +stages = Upper.stages(options,plans)
  +query : Relaxed.Query = Relaxed.Query{Assembly.assembled_model(12n,10n,fixed),cap,Rep.border(Frontier.compile())}
  +width = List.length(&2,+List<Upper.Byte>,options)
  +original = List.length(&2,+List<Upper.Byte>,plain)
  +len = List.length(&2,Count.Fixed,fixed)
  +exact = Equal.trans(Nat,width,original,10n,MaskProof.length_same(column,limit,plain),
    Equal.trans(Nat,original,len,10n,Width.masked_columns_length(ones,zeros,fixed),Width.masks_length(10n,prefix)))
  +size = A.le_left(10n,width,List.length(&2,+List<Game.Shape>,plans),Equal.sym(Nat,width,10n,exact),{==})
  (Equal.cong(Bool,Upper.Receipt,legal => Bound.result(Bound.scan_with(~Merge.scan_charged,legal,Relaxed.full_height(cap),fixed,options,depth,cap,fuel)),
      Masks.available(options),False{},absent),
    Equal.cong(+List<Row.Entry>,Nat,Relaxed.mass,Relaxed.from_stages(query,stages),[],Empty.missing(options,plans,query,size,absent)))
