import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./CodecArrayMassLaws.bend as ArrayMass
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofWeightedLaws.bend as Weight
import ./CodecRoofWholeSource.bend as WholeProof
import ./CodecRoofWholeSourceLaws.bend as Whole
import ./CodecRoofDirectStepLaws.bend as Laws
import ./CodecRoofBackwardModel.bend as Model
import ./CodecRoofChoiceMassLaws.bend as Choice
import ./CodecRoofStageScoreLaws.bend as Stage

def choice_exact(~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  blocked: Bool,+query: Bin.Bin,+tail: +List<Upper.Stage>,+key: Merge.Key,+shapes: +List<Game.Shape>,
  +byte: Upper.Byte,+holes: Nat,+odd: Bool) ->
  {Stage.gate(~Bin.Bin,~Model.fixed_score(~project,~represent,tail),~project,blocked,represent(byte),byte,
      Choice.Source{query,Bin.cap(query),Merge.cursor(key),shapes},holes,odd) ==
    Model.admit(blocked,_ => Stage.open_score(~Bin.Bin,~Model.fixed_score(~project,~represent,tail),~project,represent(byte),byte,
      Choice.Source{query,Bin.cap(query),Merge.cursor(key),shapes},holes,odd)) : Nat}:
  match blocked:
    case True{}: {==}
    case False{}: {==}

def options_exact(~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  +query: Bin.Bin,+stage: Upper.Stage,+tail: +List<Upper.Stage>,options: +List<Upper.Byte>,+key: Merge.Key,+holes: Nat,+odd: Bool) ->
  {Stage.raw_score(~Bin.Bin,~Model.fixed_score(~project,~represent,tail),~project,~represent,options,
      Choice.Source{query,Bin.cap(query),Merge.cursor(key),Model.stage_shapes(stage)},holes,odd) ==
    Model.fixed_options(~project,~represent,Con{stage,tail},options,query,key,holes,odd) : Nat}:
  match stage options:
    case Upper.Stage{_,_} Nil{}: {==}
    case Upper.Stage{_,+shapes} Con{Upper.Byte{+bits,+cost,+cells},+rest}:
      +byte : Upper.Byte = Upper.Byte{bits,cost,cells}
      +source : Choice.Source<Bin.Bin> = Choice.Source{query,Bin.cap(query),Merge.cursor(key),shapes}
      +blocked = Choice.blocked(~Bin.Bin,source,represent(byte))
      +left = Stage.byte_score(~Bin.Bin,~Model.fixed_score(~project,~represent,tail),~project,~represent,byte,source,holes,odd)
      +right = Model.admit(blocked,_ => Stage.open_score(~Bin.Bin,~Model.fixed_score(~project,~represent,tail),~project,represent(byte),byte,source,holes,odd))
      +earlier = Stage.raw_score(~Bin.Bin,~Model.fixed_score(~project,~represent,tail),~project,~represent,rest,source,holes,odd)
      +later = Model.fixed_options(~project,~represent,Con{stage,tail},rest,query,key,holes,odd)
      +check = choice_exact(~project,~represent,blocked,query,tail,key,shapes,byte,holes,odd)
      Equal.trans(Nat,Nat.add(left,earlier),Nat.add(right,earlier),Nat.add(right,later),
        Equal.cong(Nat,Nat,n => Nat.add(n,earlier),left,right,check),
        Equal.cong(Nat,Nat,n => Nat.add(right,n),earlier,later,options_exact(~project,~represent,query,stage,tail,rest,key,holes,odd)))

def Laws.codec_roof_direct_score_step(project,represent,query,stage,tail,key,holes,odd):
  Upper.Stage{bytes,_} = stage
  options_exact(~project,~represent,query,stage,tail,bytes,key,holes,odd)

def keyed(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  +query: Bin.Bin,+stage: Upper.Stage,+tail: +List<Upper.Stage>,+key: Merge.Key,+bins: +List<Weights.Bin>) ->
  {Label.measure(~Whole.Column<Bin.Bin>,~mass,~Whole.score_before(~Bin.Bin,~Model.fixed_score(~project,~represent,tail),~project,~represent),
      Whole.Column{query,Bin.cap(query),stage},key,bins) ==
    Label.measure(~Bin.Bin,~mass,~Model.fixed_score(~project,~represent,Con{stage,tail}),query,key,bins) : Nat}:
  +before : Label.AtKey<Whole.Column<Bin.Bin>> = Label.AtKey{Whole.Column{query,Bin.cap(query),stage},key}
  +after : Label.AtKey<Bin.Bin> = Label.AtKey{query,key}
  Weight.codec_roof_weight_scores_agree(~Label.AtKey<Whole.Column<Bin.Bin>>,~Label.AtKey<Bin.Bin>,~mass,
    ~Label.at_key(~Whole.Column<Bin.Bin>,~Whole.score_before(~Bin.Bin,~Model.fixed_score(~project,~represent,tail),~project,~represent)),
    ~Label.at_key(~Bin.Bin,~Model.fixed_score(~project,~represent,Con{stage,tail})),
    ~before,~after,~Laws.codec_roof_direct_score_step(~project,~represent,query,stage,tail,key),bins)

def slot(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  +query: Bin.Bin,+stage: Upper.Stage,+tail: +List<Upper.Stage>,+value: Merge.Slot) ->
  {Observe.slot_amount(~Whole.Column<Bin.Bin>,~Label.measure(~Whole.Column<Bin.Bin>,~mass,~Whole.score_before(~Bin.Bin,
      ~Model.fixed_score(~project,~represent,tail),~project,~represent)),Whole.Column{query,Bin.cap(query),stage},value) ==
    Observe.slot_amount(~Bin.Bin,~Label.measure(~Bin.Bin,~mass,~Model.fixed_score(~project,~represent,Con{stage,tail})),query,value) : Nat}:
  match value:
    case Merge.Open{}: {==}
    case Merge.Used{key,bins,_}: keyed(~mass,~project,~represent,query,stage,tail,key,bins)

def Laws.codec_roof_direct_score_amount(mass,project,represent,query,stage,tail,source):
  Merge.Layer{table,_,_} = source
  ArrayMass.codec_array_total_agrees(~Merge.Slot,
    ~Observe.slot_amount(~Whole.Column<Bin.Bin>,~Label.measure(~Whole.Column<Bin.Bin>,~mass,
      ~Whole.score_before(~Bin.Bin,~Model.fixed_score(~project,~represent,tail),~project,~represent)),Whole.Column{query,Bin.cap(query),stage}),
    ~Observe.slot_amount(~Bin.Bin,~Label.measure(~Bin.Bin,~mass,~Model.fixed_score(~project,~represent,Con{stage,tail})),query),
    ~slot(~mass,~project,~represent,query,stage,tail),table)
