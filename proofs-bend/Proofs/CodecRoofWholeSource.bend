import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ./CodecArrayMass.bend as ArrayProof
import ./CodecArrayMassLaws.bend as ArrayMass
import ./CodecRoofChoiceMassLaws.bend as Choice
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofSpanObservation.bend as Span
import ./CodecRoofStageScore.bend as StageProof
import ./CodecRoofStageScoreLaws.bend as Stage
import ./CodecRoofWeightedLaws.bend as Weight
import ./CodecRoofWholeSourceLaws.bend as Laws

def source(~C: Data,+context: C,+cap: Nat,stage: Upper.Stage,+key: Merge.Key) -> Choice.Source<C>:
  Upper.Stage{_,shapes} = stage
  Choice.Source{context,cap,Merge.cursor(key),shapes}

def options(stage: Upper.Stage) -> +List<Upper.Byte>:
  Upper.Stage{raw,_} = stage
  raw

def weight_at_key(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  +context: C,+cap: Nat,stage: Upper.Stage,+key: Merge.Key,+bins: +List<Weights.Bin>) ->
  {Stage.weighted_source(~C,~mass,~score,~project,~represent,
    source(~C,context,cap,stage,key),options(stage),bins) ==
    Label.measure(~Laws.Column<C>,~mass,~Laws.score_before(~C,~score,~project,~represent),Laws.Column{context,cap,stage},key,bins) : Nat}:
  match stage:
    case Upper.Stage{+raw,+shapes}:
      +prior : Choice.Source<C> = Choice.Source{context,cap,Merge.cursor(key),shapes}
      +located : Label.AtKey<Laws.Column<C>> = Label.AtKey{Laws.Column{context,cap,stage},key}
      Weight.codec_roof_weight_scores_agree(~Unit,~Label.AtKey<Laws.Column<C>>,~mass,
        ~Weight.sum_scores(~Unit,~Upper.Byte,~Stage.fixed_byte(~C,~score,~project,~represent,prior),raw),
        ~Label.at_key(~Laws.Column<C>,~Laws.score_before(~C,~score,~project,~represent)),
        ~Unit{},~located,~(h => o => {==}),bins)

def slot_score(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  +context: C,+cap: Nat,stage: Upper.Stage,+depth: Nat,+allowance: Nat,+border: Frontier.Border,+slot: Merge.Slot) ->
  {Span.observed_slot(~C,~Label.measure(~C,~mass,~score),~project,context,
      Laws.pass(~C,~represent,Laws.Column{context,cap,stage},depth,allowance,border),slot) ==
    Observe.slot_amount(~Laws.Column<C>,~Label.measure(~Laws.Column<C>,~mass,~Laws.score_before(~C,~score,~project,~represent)),
      Laws.Column{context,cap,stage},slot) : Nat}:
  match stage slot:
    case Upper.Stage{_,_} Merge.Open{}: {==}
    case Upper.Stage{+raw,+shapes} Merge.Used{+key,+bins,_}:
      +prior : Choice.Source<C> = Choice.Source{context,cap,Merge.cursor(key),shapes}
      +pass = Laws.pass(~C,~represent,Laws.Column{context,cap,stage},depth,allowance,border)
      +seen = Span.observed_slot(~C,~Label.measure(~C,~mass,~score),~project,context,pass,slot)
      +middle = Stage.weighted_source(~C,~mass,~score,~project,~represent,prior,raw,bins)
      +wanted = Label.measure(~Laws.Column<C>,~mass,~Laws.score_before(~C,~score,~project,~represent),Laws.Column{context,cap,stage},key,bins)
      Equal.trans(Nat,seen,middle,wanted,
        Stage.codec_roof_grouped_source_score(~C,~mass,~score,~project,~represent,prior,raw,bins),
        weight_at_key(~C,~mass,~score,~project,~represent,context,cap,stage,key,bins))

def Laws.codec_roof_whole_source_score(C,mass,score,project,represent,context,cap,stage,depth,allowance,border,table):
  +column : Laws.Column<C> = Laws.Column{context,cap,stage}
  +pass = Laws.pass(~C,~represent,column,depth,allowance,border)
  ArrayMass.codec_array_total_agrees(~Merge.Slot,
    ~Span.observed_slot(~C,~Label.measure(~C,~mass,~score),~project,context,pass),
    ~Observe.slot_amount(~Laws.Column<C>,~Label.measure(~Laws.Column<C>,~mass,~Laws.score_before(~C,~score,~project,~represent)),column),
    ~slot_score(~C,~mass,~score,~project,~represent,context,cap,stage,depth,allowance,border),table)
