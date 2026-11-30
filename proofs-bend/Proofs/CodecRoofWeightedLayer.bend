import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./Arithmetic.bend as A
import ./CodecRoofWeightedLaws.bend as Weighted
import ./CodecRoofSpanMass.bend as SpanProof
import ./CodecRoofSpanMassLaws.bend as Span
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofLabelScore.bend as LabelProof
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofWeightedLayerLaws.bend as Laws

def join_adds(~C: Data,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,
  ~mass: Digits.Number -> Nat,~score: Label.Score(~C),~base: Nat,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +context: C,+key: Merge.Key,+left: +List<Weights.Bin>,+right: +List<Weights.Bin>) ->
  {Label.measure(~C,~mass,~score,context,key,Weights.merge_with(~each,left,right,base)) ==
    Nat.add(Label.measure(~C,~mass,~score,context,key,left),Label.measure(~C,~mass,~score,context,key,right)) : Nat}:
  Weighted.codec_roof_merge_observation(~Label.AtKey<C>,~each,~(_ => mass),~Label.at_key(~C,~score),~(_ => base),~(_ => sum),
    Label.AtKey{context,key},left,right)

def empty(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),+context: C,+key: Merge.Key) ->
  {Label.measure(~C,~mass,~score,context,key,[]) == 0n : Nat}:
  {==}

def Laws.codec_roof_weighted_scan(C,each,mass,score,base,sum,project,context,depth,allowance,cap,shapes,border,raw,source,fuel,scope):
  +plan = Merge.layout_limited(depth,allowance)
  Span.codec_roof_grouped_scan_observation(~C,~(a => b => Weights.merge_with(~each,a,b,base)),~Label.measure(~C,~mass,~score),
    ~join_adds(~C,~each,~mass,~score,~base,~sum),~empty(~C,~mass,~score),~project,context,depth,allowance,cap,shapes,border,
    raw,source,Merge.fresh(plan),fuel,0n,scope,Observe.codec_roof_fresh_observation_zero(~C,~Label.measure(~C,~mass,~score),context,plan))

def one_history(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),+context: C,+seed: Merge.Key,
  zero: {mass(Digits.NumberZero{}) == 0n : Nat},unit: {mass(Digits.single(1n)) == 1n : Nat}) ->
  {Label.measure(~C,~mass,~score,context,seed,Weights.seed()) == score(context,seed,0n,False{}) : Nat}:
  +even = score(context,seed,0n,False{})
  +odd = score(context,seed,0n,True{})
  %Equal.sym(Nat,mass(Digits.single(1n)),1n,unit) :
    {Nat.add(Nat.add(Nat.mul(_,even),Nat.mul(mass(Digits.NumberZero{}),odd)),0n) == even : Nat}
  %Equal.sym(Nat,mass(Digits.NumberZero{}),0n,zero) :
    {Nat.add(Nat.add(Nat.mul(1n,even),Nat.mul(_,odd)),0n) == even : Nat}
  +once = Nat.add(even,0n)
  +twice = Nat.add(once,0n)
  Equal.trans(Nat,Nat.add(twice,0n),twice,even,A.add_zero(twice),
    Equal.trans(Nat,twice,once,even,A.add_zero(once),A.add_zero(even)))

def Laws.codec_roof_weighted_seed(C,mass,score,context,seed,plan,zero,unit):
  +value = Label.measure(~C,~mass,~score,context,seed,Weights.seed())
  Equal.trans(Nat,Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context,Merge.seeded_layer(plan,seed)),
    value,score(context,seed,0n,False{}),
    Observe.codec_roof_seed_observation_exact(~C,~Label.measure(~C,~mass,~score),context,seed,plan),
    one_history(~C,~mass,~score,context,seed,zero,unit))
