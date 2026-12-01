import Base
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game

# 302. Multipliers in the counted upper-column scan

def ChargesFit(+limit: Nat,counts: +List<Groups.Counted>) -> Data:
  match counts:
    case Nil{}: Unit
    case Con{Groups.Counted{_,ways},tail}:
      Sigma<&2,&2,{Nat.is_le(ways,limit) == True{} : Bool},_ => ChargesFit(limit,tail)>

def ChoicesFit(+limit: Nat,choices: +List<Groups.ChargedChoice>) -> Data:
  match choices:
    case Nil{}: Unit
    case Con{Groups.ChargedChoice{_,_,counts},rest}:
      Sigma<&2,&2,ChargesFit(limit,counts),_ => ChoicesFit(limit,rest)>

def StagesFit(+limit: Nat,stages: +List<Upper.Stage>) -> Data:
  match stages:
    case Nil{}: Unit
    case Con{Upper.Stage{raw,_},rest}:
      Sigma<&2,&2,{Nat.is_le(List.length(&2,Upper.Byte,raw),limit) == True{} : Bool},_ => StagesFit(limit,rest)>

# Guarantees: every materialized charge multiplicity is bounded by the input byte count.
# Why it matters: the native multiplication uses no scale larger than the original options.
law codec_roof_charge_multiplicity_bound:
  for ~key: Upper.Byte -> U32
  for +bytes: +List<Upper.Byte>
  for +limit: Nat
  for fit: {Nat.is_le(List.length(&2,Upper.Byte,bytes),limit) == True{} : Bool}
  ChoicesFit(limit,Groups.charged_choices(Groups.choices(~key,bytes)))

# Guarantees: each production masked column generates at most 240 original options.
# Why it matters: every scale used by the charged scheduler then fits the digit radix.
law codec_roof_masked_stage_option_limit:
  for +fixed: +List<Count.Fixed>
  for +ones: U32
  for +zeros: U32
  for +plans: +List<+List<Game.Shape>>
  StagesFit(240n,Upper.stages(Bound.columns(fixed,ones,zeros),plans))
