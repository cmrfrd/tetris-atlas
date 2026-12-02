import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpperRange.bend as Range
import ./CodecQuery.bend as Query
import ./CodecRoofByteOrderLaws.bend as Byte
import ./CodecRoofCorrectionLaws.bend as Receipt
import ./CodecRoofRangePhysicalLaws.bend as Physical
import ./CodecRoofRangePhysicalReceipt.bend as PhysicalReceiptProof
import ./CodecRoofRangePhysicalReceiptLaws.bend as PhysicalReceipt
import ./CodecRoofRangeRankReceiptLaws.bend as Laws
import ./CodecRoofRangeWordMass.bend as MassProof
import ./CodecRoofRangeWordMassLaws.bend as Mass
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofStructuralCapacityLaws.bend as Population
import ./CodecRoofWordIntervalLaws.bend as Interval
import ./CodecWordPopulationLaws.bend as Words

def same_cutoff(+column: Nat,+bound: Word(8n),boards: +List<Physical.Board()>) ->
  {Physical.count(column,Byte.value(8n,bound),boards) == Mass.count_layouts(column,bound,boards) : Nat}:
  match boards:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +limit = Byte.value(8n,bound)
      +first = Physical.admits(column,limit,head)
      +next = Mass.physical_test(column,bound,head)
      Query.sum_exact(Codec.size(first),Physical.count(column,limit,tail),
        Codec.size(next),Mass.count_layouts(column,bound,tail),
        Equal.cong(Bool,Nat,Codec.size,first,next,Physical.codec_roof_range_physical_cutoff(column,limit,head)),
        same_cutoff(column,bound,tail))

def skipped_is_counted(+left: Nat,+route: Words.Route,+cap: Nat,+column: Nat,+bound: Word(8n),
  at: {Words.full_size(route,8n+left) == 200n : Nat},
  aligned: {Nat.mul(column,20n) == List.length(&2,Bool,Interval.forward(route,[])) : Nat}) ->
  {Physical.physical(Interval.forward(route,[]),cap,column,Byte.value(8n,bound)) == Mass.skipped(left,route,cap,bound) : Nat}:
  +prefix = Interval.forward(route,[])
  +query : Population.Query = Population.Query{prefix,cap}
  Equal.trans(Nat,Physical.physical(prefix,cap,column,Byte.value(8n,bound)),Mass.count(column,bound,query),Mass.skipped(left,route,cap,bound),
    same_cutoff(column,bound,Population.grids(query)),
    Mass.codec_roof_range_word_mass(left,route,cap,column,bound,at,aligned))

def Laws.codec_roof_range_rank_receipt(left,route,cap,column,bound,fuel,at,aligned,inside,selected):
  +prefix = Interval.forward(route,[])
  +value = Byte.value(8n,bound)
  +base = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +fits = Bool.and(Nat.is_le(List.length(&2,Bool,prefix),200n),Nat.is_lt(column,10n))
  %skipped_is_counted(left,route,cap,column,bound,at,aligned) :
    Receipt.Sound(base,_,Range.count_config(base,Bound.charged_config(Relaxed.full_height(cap),fits),prefix,column,value,fuel))
  PhysicalReceipt.codec_roof_range_physical_receipt(~Interval.forward(route,[]),~cap,~fuel,~column,~Byte.value(8n,bound),inside,selected)
