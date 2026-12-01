import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBackwardModel.bend as Model
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofWholeSourceLaws.bend as Whole

# 175. Direct continuation scores through one native column

def amount(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  +query: Bin.Bin,+stages: +List<Upper.Stage>,layer: Merge.Layer) -> Nat:
  Observe.layer_amount(~Bin.Bin,~Label.measure(~Bin.Bin,~mass,~Model.fixed_score(~project,~represent,stages)),query,layer)

# Guarantees: the direct backward count applies exactly the previous column's continuation score to its suffix.
# Why it matters: both the checked weighted fold and a concrete selector can use the same recursion.
law codec_roof_direct_score_step:
  for ~project: Upper.Cursor -> Merge.Key
  for ~represent: Upper.Byte -> U32
  for +query: Bin.Bin
  for +stage: Upper.Stage
  for +tail: +List<Upper.Stage>
  for +key: Merge.Key
  for +holes: Nat
  for +odd: Bool
  {Whole.score_before(~Bin.Bin,~Model.fixed_score(~project,~represent,tail),~project,~represent,
      Whole.Column{query,Bin.cap(query),stage},key,holes,odd) ==
    Model.fixed_score(~project,~represent,Con{stage,tail})(query,key,holes,odd) : Nat}

# Guarantees: the one-step source amount is exactly the source layer's backward score for the entire remaining schedule.
# Why it matters: the scheduler can use one fixed score context at every recursion depth.
law codec_roof_direct_score_amount:
  for ~mass: Digits.Number -> Nat
  for ~project: Upper.Cursor -> Merge.Key
  for ~represent: Upper.Byte -> U32
  for +query: Bin.Bin
  for +stage: Upper.Stage
  for +tail: +List<Upper.Stage>
  for source: Merge.Layer
  {Whole.layer_before(~Bin.Bin,~mass,~Model.fixed_score(~project,~represent,tail),~project,~represent,Whole.Column{query,Bin.cap(query),stage},source) ==
    amount(~mass,~project,~represent,query,Con{stage,tail},source) : Nat}
