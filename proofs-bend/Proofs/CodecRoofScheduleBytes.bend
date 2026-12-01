import Base
import ../Tetris/CodecRoofBound.bend as Mask
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/Game.bend as Game
import ./CodecRoofByteBoundLaws.bend as Bound
import ./CodecRoofByteBound.bend as ByteProof
import ./CodecRoofGroupsLaws.bend as G
import ./CodecRoofGroups.bend as GroupProof
import ./Equality.bend as Logic
import ./CodecRoofScheduleBytesLaws.bend as Laws

def same_cost(+byte: Upper.Byte) -> {G.cost(byte) == Upper.byte_cost(byte) : Nat}:
  Upper.Byte{_,_,_} = byte
  {==}

def Laws.codec_roof_schedule_bytes_fit(bytes, yes):
  match bytes:
    case Nil{}: Unit{}
    case Con{+head,+tail}:
      +head_ok = Nat.is_le(Upper.byte_cost(head),7n)
      +tail_ok = Upper.bytes_bounded(tail)
      (Equal.trans(Bool,Nat.is_le(G.cost(head),7n),head_ok,True{},
        Equal.cong(Nat,Bool,n => Nat.is_le(n,7n),G.cost(head),Upper.byte_cost(head),same_cost(head)),
        Logic.and_left(head_ok,tail_ok,yes)),Laws.codec_roof_schedule_bytes_fit(tail,Logic.and_right(head_ok,tail_ok,yes)))

def ColumnsFit(options: +List<+List<Upper.Byte>>) -> Data:
  match options:
    case Nil{}: Unit
    case Con{head,tail}: Sigma<&2,&2,{Upper.bytes_bounded(head) == True{} : Bool},_ => ColumnsFit(tail)>

def column_bounds(+fixed: +List<Count.Fixed>) -> ColumnsFit(Upper.columns(fixed)):
  match fixed:
    case Nil{}: Unit{}
    case Con{Count.Fixed{ones,zeros},rest}:
      (Bound.codec_roof_upper_options_bounded(U32.shrn(ones,12n),U32.shrn(zeros,12n)),column_bounds(rest))

def schedule_fit(+raw: +List<+List<Upper.Byte>>,+plans: +List<+List<Game.Shape>>,ready: ColumnsFit(raw)) ->
  Laws.StageFit(Upper.stages(raw,plans)):
  match raw plans:
    case Nil{} _: Unit{}
    case Con{_,_} Nil{}: Unit{}
    case Con{+options,+rest} Con{_,+later}:
      (head,tail) = ready
      (head,schedule_fit(rest,later,tail))

def Laws.codec_roof_prefix_schedule_bytes_bounded(prefix, plans):
  +fixed = Upper.masks(10n,prefix)
  schedule_fit(Upper.columns(fixed),plans,column_bounds(fixed))

def masked_bounds(+ones: U32,+zeros: U32,fixed: +List<Count.Fixed>) -> ColumnsFit(Mask.columns(fixed,ones,zeros)):
  match fixed:
    case Nil{}: Unit{}
    case Con{Count.Fixed{yes,no},tail}:
      (Bound.codec_roof_upper_options_bounded(U32.or(ones,U32.shrn(yes,12n)),U32.or(zeros,U32.shrn(no,12n))),
        masked_bounds(ones,zeros,tail))

def Laws.codec_roof_masked_schedule_bytes_bounded(fixed,ones,zeros,plans):
  schedule_fit(Mask.columns(fixed,ones,zeros),plans,masked_bounds(ones,zeros,fixed))
