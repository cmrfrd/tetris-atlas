import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofChargeExpand.bend as ExpandProof
import ./CodecRoofChargeExpandLaws.bend as Expand
import ./CodecRoofChargeFold.bend as FoldProof
import ./CodecRoofChargeFoldLaws.bend as Fold
import ./CodecRoofChargeScale.bend as ScaleProof
import ./CodecRoofChargeScaleLaws.bend as Scale
import ./CodecRoofGroupMassLaws.bend as Plain
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofChargeReferenceLaws.bend as Laws

type Source<-C: Data> is Data:
  Source{context: C, pass: Expand.Pass, before: Upper.Cursor, column: U32, bins: +List<Weights.Bin>}

def unscaled(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),+input: Source<C>,charge: Groups.Charge) -> Nat:
  Source{context,Expand.Pass{_,_,cap,_,_},before,column,bins} = input
  Groups.Charge{ceiling,cost,odd} = charge
  Label.measure(~C,~mass,~score,context,Merge.relaxed_step(before,column,ceiling),Weights.shift(bins,cost,odd,cap))

def sum_exact(+a: Nat,+b: Nat,+c: Nat,+d: Nat,head: {a == c : Nat},tail: {b == d : Nat}) ->
  {Nat.add(a,b) == Nat.add(c,d) : Nat}:
  Equal.trans(Nat,Nat.add(a,b),Nat.add(c,b),Nat.add(c,d),
    Equal.cong(Nat,Nat,n => Nat.add(n,b),a,c,head),Equal.cong(Nat,Nat,n => Nat.add(c,n),b,d,tail))

def scaled(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),~scales: Laws.ExactScale(~mass),
  +context: C,+pass: Expand.Pass,+before: Upper.Cursor,+column: U32,+bins: +List<Weights.Bin>,+charge: Groups.Charge,+ways: Nat) ->
  {Expand.amount(~C,~Label.measure(~C,~mass,~score),context,pass,before,column,ways,charge,bins) ==
    Nat.mul(ways,unscaled(~C,~mass,~score,Source{context,pass,before,column,bins},charge)) : Nat}:
  Expand.Pass{_,_,cap,_,_} = pass
  Groups.Charge{ceiling,cost,odd} = charge
  Scale.codec_roof_scale_shift_observation(~Label.AtKey<C>,~(_ => mass),~Label.at_key(~C,~score),~Digits.scale_weight,~(_ => scales),
    Label.AtKey{context,Merge.relaxed_step(before,column,ceiling)},ways,cost,odd,cap,bins)

def scaled_list(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),~scales: Laws.ExactScale(~mass),
  +context: C,+pass: Expand.Pass,+before: Upper.Cursor,+column: U32,+bins: +List<Weights.Bin>,charges: +List<Groups.Counted>) ->
  {Expand.charges_amount(~C,~Label.measure(~C,~mass,~score),context,pass,before,column,bins,charges) ==
    Fold.charge_sum(~Source<C>,~unscaled(~C,~mass,~score),Source{context,pass,before,column,bins},charges) : Nat}:
  match charges:
    case Nil{}: {==}
    case Con{Groups.Counted{+charge,+ways},+rest}:
      +input : Source<C> = Source{context,pass,before,column,bins}
      sum_exact(Expand.amount(~C,~Label.measure(~C,~mass,~score),context,pass,before,column,ways,charge,bins),
        Expand.charges_amount(~C,~Label.measure(~C,~mass,~score),context,pass,before,column,bins,rest),
        Nat.mul(ways,unscaled(~C,~mass,~score,input,charge)),Fold.charge_sum(~Source<C>,~unscaled(~C,~mass,~score),input,rest),
        scaled(~C,~mass,~score,~scales,context,pass,before,column,bins,charge,ways),
        scaled_list(~C,~mass,~score,~scales,context,pass,before,column,bins,rest))

def raw_step(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),
  +context: C,+depth: Nat,+allowance: Nat,+cap: Nat,+shapes: +List<Game.Shape>,+border: Frontier.Border,
  +before: Upper.Cursor,+column: U32,+bins: +List<Weights.Bin>,+byte: Upper.Byte) ->
  {unscaled(~C,~mass,~score,Source{context,Expand.Pass{depth,allowance,cap,shapes,border},before,column,bins},Groups.charge(byte)) ==
    Observe.shifted_amount(~C,~Label.measure(~C,~mass,~score),~Merge.relaxed_key,context,cap,before,column,byte,bins) : Nat}:
  Upper.Cursor{Upper.Tail{_,_,_},_,_,_,_,_} = before
  Upper.Byte{_,_,_} = byte
  {==}

def raw_list(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),
  +context: C,+depth: Nat,+allowance: Nat,+cap: Nat,+shapes: +List<Game.Shape>,+border: Frontier.Border,
  +before: Upper.Cursor,+column: U32,+bins: +List<Weights.Bin>,bytes: +List<Upper.Byte>) ->
  {Fold.original_charges(~Source<C>,~unscaled(~C,~mass,~score),Source{context,Expand.Pass{depth,allowance,cap,shapes,border},before,column,bins},bytes) ==
    Plain.observed_bytes(~C,~Label.measure(~C,~mass,~score),~Merge.relaxed_key,context,cap,before,column,bytes,bins) : Nat}:
  match bytes:
    case Nil{}: {==}
    case Con{+byte,+rest}:
      +input : Source<C> = Source{context,Expand.Pass{depth,allowance,cap,shapes,border},before,column,bins}
      sum_exact(unscaled(~C,~mass,~score,input,Groups.charge(byte)),Fold.original_charges(~Source<C>,~unscaled(~C,~mass,~score),input,rest),
        Observe.shifted_amount(~C,~Label.measure(~C,~mass,~score),~Merge.relaxed_key,context,cap,before,column,byte,bins),
        Plain.observed_bytes(~C,~Label.measure(~C,~mass,~score),~Merge.relaxed_key,context,cap,before,column,rest,bins),
        raw_step(~C,~mass,~score,context,depth,allowance,cap,shapes,border,before,column,bins,byte),
        raw_list(~C,~mass,~score,context,depth,allowance,cap,shapes,border,before,column,bins,rest))

def cap_of(pass: Expand.Pass) -> Nat:
  Expand.Pass{_,_,cap,_,_} = pass
  cap

def choice_exact(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),~scales: Laws.ExactScale(~mass),
  blocked: Bool,+context: C,+pass: Expand.Pass,+source: Upper.Cursor,+column: U32,+bins: +List<Weights.Bin>,+bytes: +List<Upper.Byte>) ->
  {Expand.choice_amount(~C,~Label.measure(~C,~mass,~score),blocked,context,pass,source,column,bins,Groups.count_charges(bytes)) ==
    Plain.observed_choice(~C,~Label.measure(~C,~mass,~score),~Merge.relaxed_key,blocked,context,cap_of(pass),source,column,bytes,bins) : Nat}:
  match blocked pass:
    case True{} _: {==}
    case False{} Expand.Pass{+depth,+allowance,+cap,+shapes,+border}:
      +input : Source<C> = Source{context,pass,source,column,bins}
      +computed = Expand.charges_amount(~C,~Label.measure(~C,~mass,~score),context,pass,source,column,bins,Groups.count_charges(bytes))
      +counted = Fold.charge_sum(~Source<C>,~unscaled(~C,~mass,~score),input,Groups.count_charges(bytes))
      +raw = Fold.original_charges(~Source<C>,~unscaled(~C,~mass,~score),input,bytes)
      +plain = Plain.observed_bytes(~C,~Label.measure(~C,~mass,~score),~Merge.relaxed_key,context,cap,source,column,bytes,bins)
      Equal.trans(Nat,computed,counted,plain,scaled_list(~C,~mass,~score,~scales,context,pass,source,column,bins,Groups.count_charges(bytes)),
        Equal.trans(Nat,counted,raw,plain,Fold.codec_roof_counted_charges_exact(~Source<C>,~unscaled(~C,~mass,~score),input,bytes),
          raw_list(~C,~mass,~score,context,depth,allowance,cap,shapes,border,source,column,bins,bytes)))

def Laws.codec_roof_charged_options_exact(C,mass,score,scales,context,pass,source,bins,options):
  match pass options:
    case Expand.Pass{_,_,+cap,_,_} Nil{}: {==}
    case Expand.Pass{_,_,+cap,_,_} Con{Groups.Choice{+column,_,+bytes},+rest}:
      +blocked = Expand.denied(pass,source,column)
      sum_exact(Expand.choice_amount(~C,~Label.measure(~C,~mass,~score),blocked,context,pass,source,column,bins,Groups.count_charges(bytes)),
        Expand.groups_amount(~C,~Label.measure(~C,~mass,~score),context,pass,source,bins,Groups.charged_choices(rest)),
        Plain.observed_choice(~C,~Label.measure(~C,~mass,~score),~Merge.relaxed_key,blocked,context,cap,source,column,bytes,bins),
        Laws.plain_amount(~C,~mass,~score,context,pass,source,bins,rest),
        choice_exact(~C,~mass,~score,~scales,blocked,context,pass,source,column,bins,bytes),
        Laws.codec_roof_charged_options_exact(~C,~mass,~score,~scales,context,pass,source,bins,rest))
