import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./Arithmetic.bend as A
import ./CodecFactorOrder.bend as Order
import ./CodecRoofWeighted.bend as WeightedProof
import ./CodecRoofWeightedLaws.bend as Weighted
import ./CodecRoofSpanMass.bend as SpanProof
import ./CodecRoofSpanMassLaws.bend as Span
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofWeights.bend as WeightProof
import ./CodecRoofWeightsLaws.bend as Coefficients
import ./CodecRoofWeightedLayerLaws.bend as Laws

def join_adds(~C: Data,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,
  ~mass: Digits.Number -> Nat,~score: Laws.Score(~C),~base: Nat,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +context: C,+key: Merge.Key,+left: +List<Weights.Bin>,+right: +List<Weights.Bin>) ->
  {Laws.measure(~C,~mass,~score,context,key,Weights.merge_with(~each,left,right,base)) ==
    Nat.add(Laws.measure(~C,~mass,~score,context,key,left),Laws.measure(~C,~mass,~score,context,key,right)) : Nat}:
  Weighted.codec_roof_merge_observation(~Laws.AtKey<C>,~each,~(_ => mass),~Laws.at_key(~C,~score),~(_ => base),~(_ => sum),
    Laws.AtKey{context,key},left,right)

def empty(~C: Data,~mass: Digits.Number -> Nat,~score: Laws.Score(~C),+context: C,+key: Merge.Key) ->
  {Laws.measure(~C,~mass,~score,context,key,[]) == 0n : Nat}:
  {==}

def Laws.codec_roof_byte_weight_pullback(C,mass,score,project,context,cap,cursor,column,byte,bins):
  Upper.Byte{_,cost,cells} = byte
  +key = project(Upper.with_column(cursor,column,byte))
  Weighted.codec_roof_shift_observation(~Laws.AtKey<C>,~(_ => mass),~Laws.at_key(~C,~score),Laws.AtKey{context,key},
    cost,Nat.is_eq(Nat.mod(cells,2n),1n),cap,bins)

def Laws.codec_roof_weighted_scan(C,each,mass,score,base,sum,project,context,depth,allowance,cap,shapes,border,raw,source,fuel,scope):
  +plan = Merge.layout_limited(depth,allowance)
  Span.codec_roof_grouped_scan_observation(~C,~(a => b => Weights.merge_with(~each,a,b,base)),~Laws.measure(~C,~mass,~score),
    ~join_adds(~C,~each,~mass,~score,~base,~sum),~empty(~C,~mass,~score),~project,context,depth,allowance,cap,shapes,border,
    raw,source,Merge.fresh(plan),fuel,0n,scope,Observe.codec_roof_fresh_observation_zero(~C,~Laws.measure(~C,~mass,~score),context,plan))

def one_history(~C: Data,~mass: Digits.Number -> Nat,~score: Laws.Score(~C),+context: C,+seed: Merge.Key,
  zero: {mass(Digits.NumberZero{}) == 0n : Nat},unit: {mass(Digits.single(1n)) == 1n : Nat}) ->
  {Laws.measure(~C,~mass,~score,context,seed,Weights.seed()) == score(context,seed,0n,False{}) : Nat}:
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
  +value = Laws.measure(~C,~mass,~score,context,seed,Weights.seed())
  Equal.trans(Nat,Observe.layer_amount(~C,~Laws.measure(~C,~mass,~score),context,Merge.seeded_layer(plan,seed)),
    value,score(context,seed,0n,False{}),
    Observe.codec_roof_seed_observation_exact(~C,~Laws.measure(~C,~mass,~score),context,seed,plan),
    one_history(~C,~mass,~score,context,seed,zero,unit))

def scale_zero(n: Nat) -> {Nat.mul(n,0n) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n+k: scale_zero(k)

def zero_gate(accept: Bool) -> {0n == Bool.pick(Nat,accept,0n,0n) : Nat}:
  match accept:
    case False{}: {==}
    case True{}: {==}

def picked_bin(accept: Bool,same_holes: Bool,odd: Bool,+even: Nat,+uneven: Nat) ->
  {Nat.add(Nat.mul(even,Laws.indicator(accept,same_holes,odd,False{})),
      Nat.mul(uneven,Laws.indicator(accept,same_holes,odd,True{}))) ==
    Bool.pick(Nat,accept,Bool.pick(Nat,same_holes,Bool.pick(Nat,odd,uneven,even),0n),0n) : Nat}:
  match accept same_holes odd:
    case False{} _ _:
      %Equal.sym(Nat,Nat.mul(even,0n),0n,scale_zero(even)) : {Nat.add(_,Nat.mul(uneven,0n)) == 0n : Nat}
      scale_zero(uneven)
    case True{} False{} _:
      %Equal.sym(Nat,Nat.mul(even,0n),0n,scale_zero(even)) : {Nat.add(_,Nat.mul(uneven,0n)) == 0n : Nat}
      scale_zero(uneven)
    case True{} True{} False{}:
      %Equal.sym(Nat,Nat.mul(even,1n),even,Order.mul_one(even)) : {Nat.add(_,Nat.mul(uneven,0n)) == even : Nat}
      %Equal.sym(Nat,Nat.mul(uneven,0n),0n,scale_zero(uneven)) : {Nat.add(even,_) == even : Nat}
      A.add_zero(even)
    case True{} True{} True{}:
      %Equal.sym(Nat,Nat.mul(even,0n),0n,scale_zero(even)) : {Nat.add(_,Nat.mul(uneven,1n)) == uneven : Nat}
      Order.mul_one(uneven)

def picked_digits(~mass: Digits.Number -> Nat,+accept: Bool,+same_holes: Bool,odd: Bool,+even: Digits.Number,+uneven: Digits.Number) ->
  {Nat.add(Nat.mul(mass(even),Laws.indicator(accept,same_holes,odd,False{})),
      Nat.mul(mass(uneven),Laws.indicator(accept,same_holes,odd,True{}))) ==
    Bool.pick(Nat,accept,Bool.pick(Nat,same_holes,mass(Bool.pick(Digits.Number,odd,uneven,even)),0n),0n) : Nat}:
  match odd:
    case False{}: picked_bin(accept,same_holes,False{},mass(even),mass(uneven))
    case True{}: picked_bin(accept,same_holes,True{},mass(even),mass(uneven))

def Laws.codec_roof_terminal_bin_observation(mass,key,cap,border,holes,odd,bins):
  match bins:
    case Nil{}: zero_gate(Upper.terminal(Merge.cursor(key),cap,border))
    case Con{Weights.Bin{+label,+even,+uneven},+tail}:
      +accept = Upper.terminal(Merge.cursor(key),cap,border)
      +query : Laws.TerminalBin = Laws.TerminalBin{cap,border,holes,odd}
      +head = Coefficients.coefficient_mass(~(_ => mass),0n,holes,odd,Weights.Bin{label,even,uneven})
      +rest = Coefficients.total_mass(~(_ => mass),0n,holes,odd,tail)
      +left = Nat.mul(mass(even),Laws.indicator(accept,Nat.is_eq(label,holes),odd,False{}))
      +right = Nat.mul(mass(uneven),Laws.indicator(accept,Nat.is_eq(label,holes),odd,True{}))
      +tail_mass = Laws.measure(~Laws.TerminalBin,~mass,~Laws.terminal_score,query,key,tail)
      %Equal.sym(Nat,Nat.add(left,right),Bool.pick(Nat,accept,head,0n),
        picked_digits(~mass,accept,Nat.is_eq(label,holes),odd,even,uneven)) :
        {Nat.add(_,tail_mass) == Bool.pick(Nat,accept,Nat.add(head,rest),0n) : Nat}
      %Equal.sym(Nat,tail_mass,Bool.pick(Nat,accept,rest,0n),
        Laws.codec_roof_terminal_bin_observation(~mass,key,cap,border,holes,odd,tail)) :
        {Nat.add(Bool.pick(Nat,accept,head,0n),_) == Bool.pick(Nat,accept,Nat.add(head,rest),0n) : Nat}
      Equal.sym(Nat,Bool.pick(Nat,accept,Nat.add(head,rest),0n),
        Nat.add(Bool.pick(Nat,accept,head,0n),Bool.pick(Nat,accept,rest,0n)),
        WeightProof.gated_sum(accept,head,rest,Nat.add(head,rest),{==}))
