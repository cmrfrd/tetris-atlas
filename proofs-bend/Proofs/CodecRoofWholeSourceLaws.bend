import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ./CodecArrayMassLaws.bend as ArrayMass
import ./CodecRoofChoiceMassLaws.bend as Choice
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofSpanObservation.bend as Span
import ./CodecRoofStageScoreLaws.bend as Stage

# 161. Continuation scores on a whole source layer

type Column<-C: Data> is Data:
  Column{context: C,cap: Nat,stage: Upper.Stage}

def score_before(~C: Data,~score: Label.Score(~C),~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  +column: Column<C>,+key: Merge.Key,+holes: Nat,+odd: Bool) -> Nat:
  Column{context,cap,Upper.Stage{raw,shapes}} = column
  Stage.raw_score(~C,~score,~project,~represent,raw,Choice.Source{context,cap,Merge.cursor(key),shapes},holes,odd)

def pass(~C: Data,~represent: Upper.Byte -> U32,+column: Column<C>,+depth: Nat,+allowance: Nat,+border: Frontier.Border) -> Span.Pass:
  Column{_,cap,Upper.Stage{raw,shapes}} = column
  Span.Pass{depth,allowance,cap,shapes,border,Groups.choices(~represent,raw)}

def layer_before(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  +column: Column<C>,source: Merge.Layer) -> Nat:
  Observe.layer_amount(~Column<C>,~Label.measure(~Column<C>,~mass,~score_before(~C,~score,~project,~represent)),column,source)

# Guarantees: the whole table's slot contributions equal one observation at the pulled-back continuation score.
# Why it matters: adjacent column stages can share a single type of observation on their intermediate layer.
law codec_roof_whole_source_score:
  for ~C: Data
  for ~mass: Digits.Number -> Nat
  for ~score: Label.Score(~C)
  for ~project: Upper.Cursor -> Merge.Key
  for ~represent: Upper.Byte -> U32
  for +context: C
  for +cap: Nat
  for +stage: Upper.Stage
  for +depth: Nat
  for +allowance: Nat
  for +border: Frontier.Border
  for table: Array<Merge.Slot>
  {ArrayMass.total(~Merge.Slot,~Span.observed_slot(~C,~Label.measure(~C,~mass,~score),~project,context,
      pass(~C,~represent,Column{context,cap,stage},depth,allowance,border)),table) ==
    Observe.table_amount(~Column<C>,~Label.measure(~Column<C>,~mass,~score_before(~C,~score,~project,~represent)),Column{context,cap,stage},table) : Nat}
