import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofTerminalObservation.bend as Bin
import ./CodecRoofWholeSourceLaws.bend as Whole

# 166. Backward continuation scores for the native roof schedule

def cap(bin: Bin.Bin) -> Nat:
  Bin.Bin{limit,_,_,_} = bin
  limit

def score(~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,stages: +List<Upper.Stage>) -> Label.Score(~Bin.Bin):
  match stages:
    case Nil{}: Bin.score
    case Con{head,tail}:
      query => key => holes => odd =>
        Whole.score_before(~Bin.Bin,~score(~project,~represent,tail),~project,~represent,Whole.Column{query,cap(query),head},key,holes,odd)

def amount(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  +query: Bin.Bin,+stages: +List<Upper.Stage>,layer: Merge.Layer) -> Nat:
  Observe.layer_amount(~Bin.Bin,~Label.measure(~Bin.Bin,~mass,~score(~project,~represent,stages)),query,layer)

# Guarantees: the one-step source amount is exactly the source layer's backward score for the entire remaining schedule.
# Why it matters: the scheduler can use one fixed score context at every recursion depth.
law codec_roof_backward_amount:
  for ~mass: Digits.Number -> Nat
  for ~project: Upper.Cursor -> Merge.Key
  for ~represent: Upper.Byte -> U32
  for +query: Bin.Bin
  for +stage: Upper.Stage
  for +tail: +List<Upper.Stage>
  for source: Merge.Layer
  {Whole.layer_before(~Bin.Bin,~mass,~score(~project,~represent,tail),~project,~represent,Whole.Column{query,cap(query),stage},source) ==
    amount(~mass,~project,~represent,query,Con{stage,tail},source) : Nat}
