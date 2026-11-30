import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecArrayMassLaws.bend as ArrayMass
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofTerminalObservation.bend as Bin
import ./CodecRoofWeightedLaws.bend as Weight
import ./CodecRoofWholeSource.bend as WholeProof
import ./CodecRoofWholeSourceLaws.bend as Whole
import ./CodecRoofBackwardLaws.bend as Laws

def keyed(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  +query: Bin.Bin,+stage: Upper.Stage,+tail: +List<Upper.Stage>,+key: Merge.Key,+bins: +List<Weights.Bin>) ->
  {Label.measure(~Whole.Column<Bin.Bin>,~mass,~Whole.score_before(~Bin.Bin,~Laws.score(~project,~represent,tail),~project,~represent),
      Whole.Column{query,Laws.cap(query),stage},key,bins) ==
    Label.measure(~Bin.Bin,~mass,~Laws.score(~project,~represent,Con{stage,tail}),query,key,bins) : Nat}:
  +before : Label.AtKey<Whole.Column<Bin.Bin>> = Label.AtKey{Whole.Column{query,Laws.cap(query),stage},key}
  +after : Label.AtKey<Bin.Bin> = Label.AtKey{query,key}
  Weight.codec_roof_weight_scores_agree(~Label.AtKey<Whole.Column<Bin.Bin>>,~Label.AtKey<Bin.Bin>,~mass,
    ~Label.at_key(~Whole.Column<Bin.Bin>,~Whole.score_before(~Bin.Bin,~Laws.score(~project,~represent,tail),~project,~represent)),
    ~Label.at_key(~Bin.Bin,~Laws.score(~project,~represent,Con{stage,tail})),
    ~before,~after,~(holes => odd => {==}),bins)

def slot(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  +query: Bin.Bin,+stage: Upper.Stage,+tail: +List<Upper.Stage>,+value: Merge.Slot) ->
  {Observe.slot_amount(~Whole.Column<Bin.Bin>,~Label.measure(~Whole.Column<Bin.Bin>,~mass,~Whole.score_before(~Bin.Bin,
      ~Laws.score(~project,~represent,tail),~project,~represent)),Whole.Column{query,Laws.cap(query),stage},value) ==
    Observe.slot_amount(~Bin.Bin,~Label.measure(~Bin.Bin,~mass,~Laws.score(~project,~represent,Con{stage,tail})),query,value) : Nat}:
  match value:
    case Merge.Open{}: {==}
    case Merge.Used{key,bins,_}: keyed(~mass,~project,~represent,query,stage,tail,key,bins)

def Laws.codec_roof_backward_amount(mass,project,represent,query,stage,tail,source):
  Merge.Layer{table,_,_} = source
  ArrayMass.codec_array_total_agrees(~Merge.Slot,
    ~Observe.slot_amount(~Whole.Column<Bin.Bin>,~Label.measure(~Whole.Column<Bin.Bin>,~mass,
      ~Whole.score_before(~Bin.Bin,~Laws.score(~project,~represent,tail),~project,~represent)),Whole.Column{query,Laws.cap(query),stage}),
    ~Observe.slot_amount(~Bin.Bin,~Label.measure(~Bin.Bin,~mass,~Laws.score(~project,~represent,Con{stage,tail})),query),
    ~slot(~mass,~project,~represent,query,stage,tail),table)
