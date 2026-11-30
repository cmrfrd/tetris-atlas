import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofForwardModel.bend as Forward
import ./CodecRoofStageBudget.bend as Budget

# 171. Hole bounds on forward roof enumeration

def AtMost(+bound: Nat,states: +List<Upper.Cursor>) -> Data:
  match states:
    case Nil{}: Unit
    case Con{head,tail}:
      Sigma<&2,&2,{Nat.is_le(Forward.holes(head),bound) == True{} : Bool},_ => AtMost(bound,tail)>

# Guarantees: a bounded initial frontier and bounded byte schedule give at most 70 holes in each final cursor.
# Why it matters: the geometric histogram capacity covers the forward enumeration even if the configured cap exceeds 70.
law codec_roof_forward_hole_bound:
  for +mode: Forward.Columns
  for +stages: +List<Upper.Stage>
  for +states: +List<Upper.Cursor>
  for +cap: Nat
  for +before: Nat
  for +ready: AtMost(before,states)
  for +bounded: Budget.StageFit(stages)
  for +room: Budget.Fits(before,stages)
  AtMost(70n,Forward.forward(mode,stages,states,cap))
