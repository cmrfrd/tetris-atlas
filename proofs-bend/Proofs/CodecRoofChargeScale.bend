import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ./Arithmetic.bend as A
import ./CodecWide.bend as Wide
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofBandCount.bend as Counts
import ./CodecRoofWeighted.bend as WeightedProof
import ./CodecRoofWeightedLaws.bend as Weighted
import ./CodecRoofChargeScaleLaws.bend as Laws

def scale_term(~C: Data,~mass: @+context: C -> Digits.Number -> Nat,
  ~scale: Nat -> Digits.Number -> Digits.Number,~multiplies: Laws.Multiplies(~C,~mass,~scale),
  +context: C,+ways: Nat,+number: Digits.Number,+score: Nat) ->
  {Nat.mul(mass(context,scale(ways,number)),score) == Nat.mul(ways,Nat.mul(mass(context,number),score)) : Nat}:
  +value = mass(context,number)
  Equal.trans(Nat,Nat.mul(mass(context,scale(ways,number)),score),Nat.mul(Nat.mul(ways,value),score),
    Nat.mul(ways,Nat.mul(value,score)),
    Equal.cong(Nat,Nat,n => Nat.mul(n,score),mass(context,scale(ways,number)),Nat.mul(ways,value),multiplies(context,ways,number)),
    Wide.mul_assoc(ways,value,score))

def scale_score(~C: Data,~mass: @+context: C -> Digits.Number -> Nat,
  ~scale: Nat -> Digits.Number -> Digits.Number,~multiplies: Laws.Multiplies(~C,~mass,~scale),
  +context: C,+ways: Nat,+even: Digits.Number,+odd: Digits.Number,+a: Nat,+b: Nat) ->
  {Nat.add(Nat.mul(mass(context,scale(ways,even)),a),Nat.mul(mass(context,scale(ways,odd)),b)) ==
    Nat.mul(ways,Nat.add(Nat.mul(mass(context,even),a),Nat.mul(mass(context,odd),b))) : Nat}:
  +e = Nat.mul(mass(context,even),a)
  +o = Nat.mul(mass(context,odd),b)
  +left = Nat.mul(mass(context,scale(ways,even)),a)
  +right = Nat.mul(mass(context,scale(ways,odd)),b)
  +sum = Nat.mul(ways,Nat.add(e,o))
  Equal.trans(Nat,Nat.add(left,right),Nat.add(Nat.mul(ways,e),right),sum,
    Equal.cong(Nat,Nat,n => Nat.add(n,right),left,Nat.mul(ways,e),scale_term(~C,~mass,~scale,~multiplies,context,ways,even,a)),
    Equal.trans(Nat,Nat.add(Nat.mul(ways,e),right),Nat.add(Nat.mul(ways,e),Nat.mul(ways,o)),sum,
      Equal.cong(Nat,Nat,n => Nat.add(Nat.mul(ways,e),n),right,Nat.mul(ways,o),scale_term(~C,~mass,~scale,~multiplies,context,ways,odd,b)),
      Equal.sym(Nat,sum,Nat.add(Nat.mul(ways,e),Nat.mul(ways,o)),Wide.mul_right_sum(ways,e,o))))

def scale_list(~C: Data,~mass: @+context: C -> Digits.Number -> Nat,
  ~observe: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat,
  ~scale: Nat -> Digits.Number -> Digits.Number,~multiplies: Laws.Multiplies(~C,~mass,~scale),
  +context: C,+ways: Nat,bins: +List<Weights.Bin>) ->
  {Weighted.weight(~C,~mass,~observe,context,Weights.scale_list(~scale,ways,bins)) ==
    Nat.mul(ways,Weighted.weight(~C,~mass,~observe,context,bins)) : Nat}:
  match bins:
    case Nil{}: Equal.sym(Nat,Nat.mul(ways,0n),0n,WeightedProof.scale_zero(ways))
    case Con{Weights.Bin{+holes,+even,+odd},+rest}:
      +bin : Weights.Bin = Weights.Bin{holes,even,odd}
      +next : Weights.Bin = Weights.Bin{holes,scale(ways,even),scale(ways,odd)}
      +head = Weighted.bin_score(~C,~mass,~observe,context,bin)
      +new = Weighted.bin_score(~C,~mass,~observe,context,next)
      +tail = Weighted.weight(~C,~mass,~observe,context,rest)
      +after = Weighted.weight(~C,~mass,~observe,context,Weights.scale_list(~scale,ways,rest))
      +total = Nat.mul(ways,Nat.add(head,tail))
      Equal.trans(Nat,Nat.add(new,after),Nat.add(Nat.mul(ways,head),after),total,
        Equal.cong(Nat,Nat,n => Nat.add(n,after),new,Nat.mul(ways,head),
          scale_score(~C,~mass,~scale,~multiplies,context,ways,even,odd,observe(context,holes,False{}),observe(context,holes,True{}))),
        Equal.trans(Nat,Nat.add(Nat.mul(ways,head),after),Nat.add(Nat.mul(ways,head),Nat.mul(ways,tail)),total,
          Equal.cong(Nat,Nat,n => Nat.add(Nat.mul(ways,head),n),after,Nat.mul(ways,tail),
            scale_list(~C,~mass,~observe,~scale,~multiplies,context,ways,rest)),
          Equal.sym(Nat,total,Nat.add(Nat.mul(ways,head),Nat.mul(ways,tail)),Wide.mul_right_sum(ways,head,tail))))

def Laws.codec_roof_scale_observation(C,mass,observe,scale,multiplies,context,ways,bins):
  match ways:
    case 1n:
      +amount = Weighted.weight(~C,~mass,~observe,context,bins)
      Equal.sym(Nat,Nat.add(amount,0n),amount,A.add_zero(amount))
    case 0n: scale_list(~C,~mass,~observe,~scale,~multiplies,context,0n,bins)
    case 2n+k: scale_list(~C,~mass,~observe,~scale,~multiplies,context,2n+k,bins)

def Laws.codec_roof_scale_shift_observation(C,mass,observe,scale,multiplies,context,ways,extra,flip,cap,bins):
  +scaled = Weights.scale_bins(~scale,ways,bins)
  +after = Weighted.weight(~C,~mass,~observe,context,Weights.shift(scaled,extra,flip,cap))
  +pulled = Weighted.pullback(~C,~mass,~observe,context,extra,flip,cap,scaled)
  +old = Weighted.pullback(~C,~mass,~observe,context,extra,flip,cap,bins)
  +plain = Weighted.weight(~C,~mass,~observe,context,Weights.shift(bins,extra,flip,cap))
  Equal.trans(Nat,after,pulled,Nat.mul(ways,plain),
    Weighted.codec_roof_shift_observation(~C,~mass,~observe,context,extra,flip,cap,scaled),
    Equal.trans(Nat,pulled,Nat.mul(ways,old),Nat.mul(ways,plain),
      Laws.codec_roof_scale_observation(~C,~mass,~Weighted.prior_score(~C,~observe,extra,flip,cap),~scale,~multiplies,context,ways,bins),
      Equal.cong(Nat,Nat,n => Nat.mul(ways,n),old,plain,
        Equal.sym(Nat,plain,old,Weighted.codec_roof_shift_observation(~C,~mass,~observe,context,extra,flip,cap,bins)))))

def Laws.codec_roof_native_scale_observation(C,observe,lower,upper,context,ways,bins):
  Laws.codec_roof_scale_observation(~C,~(_ => value => Values.value(Digits.radix_at(upper,lower),value)),~observe,
    ~Digits.scale_weight_at(lower,upper),~(_ => +factor => +value => Counts.weighted_value(lower,upper,factor,value)),context,ways,bins)
