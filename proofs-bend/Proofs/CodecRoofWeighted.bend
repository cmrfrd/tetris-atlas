import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ./Arithmetic.bend as A
import ./CodecWide.bend as Wide
import ./CodecRoofBinFold.bend as Fold
import ./CodecRoofWeightedLaws.bend as Laws

def prefix_weight(~C: Data,~mass: @+context: C -> Digits.Number -> Nat,~observe: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat,
  +context: C,admitted: Bool,flip: Bool,+holes: Nat,+even: Digits.Number,+odd: Digits.Number,+tail: +List<Weights.Bin>) ->
  {Laws.weight(~C,~mass,~observe,context,Weights.prepend_if(admitted,Weights.shift_one(flip,holes,even,odd),tail)) ==
    Nat.add(Bool.pick(Nat,admitted,Laws.pair(~C,~mass,~observe,context,holes,flip,even,odd),0n),Laws.weight(~C,~mass,~observe,context,tail)) : Nat}:
  match admitted flip:
    case False{} _: {==}
    case True{} False{}: {==}
    case True{} True{}:
      +one = Nat.mul(mass(context,odd),observe(context,holes,False{}))
      +two = Nat.mul(mass(context,even),observe(context,holes,True{}))
      Equal.cong(Nat,Nat,n => Nat.add(n,Laws.weight(~C,~mass,~observe,context,tail)),Nat.add(one,two),Nat.add(two,one),A.add_comm(one,two))

def Laws.codec_roof_shift_observation(C,mass,observe,context,extra,flip,cap,bins):
  match bins:
    case Nil{}: {==}
    case Con{Weights.Bin{+holes,+even,+odd},+tail}:
      +next = Nat.add(holes,extra)
      +admitted = Nat.is_le(next,cap)
      +value = Bool.pick(Nat,admitted,Laws.pair(~C,~mass,~observe,context,next,flip,even,odd),0n)
      +shifted = Weights.shift(tail,extra,flip,cap)
      Equal.trans(Nat,Laws.weight(~C,~mass,~observe,context,Weights.shift(bins,extra,flip,cap)),
        Nat.add(value,Laws.weight(~C,~mass,~observe,context,shifted)),Laws.pullback(~C,~mass,~observe,context,extra,flip,cap,bins),
        prefix_weight(~C,~mass,~observe,context,admitted,flip,next,even,odd,shifted),
        Equal.cong(Nat,Nat,n => Nat.add(value,n),Laws.weight(~C,~mass,~observe,context,shifted),
          Laws.pullback(~C,~mass,~observe,context,extra,flip,cap,tail),Laws.codec_roof_shift_observation(~C,~mass,~observe,context,extra,flip,cap,tail)))

def term_exact(~C: Data,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~mass: @+context: C -> Digits.Number -> Nat,
  ~radix: C -> Nat,~sum: @+context: C -> @+a: Digits.Number -> @+b: Digits.Number -> {mass(context,each(radix(context),a,b)) == Nat.add(mass(context,a),mass(context,b)) : Nat},
  +context: C,+a: Digits.Number,+b: Digits.Number,+scale: Nat) ->
  {Nat.mul(mass(context,each(radix(context),a,b)),scale) == Nat.add(Nat.mul(mass(context,a),scale),Nat.mul(mass(context,b),scale)) : Nat}:
  %Equal.sym(Nat,mass(context,each(radix(context),a,b)),Nat.add(mass(context,a),mass(context,b)),sum(context,a,b)) :
    {Nat.mul(_,scale) == Nat.add(Nat.mul(mass(context,a),scale),Nat.mul(mass(context,b),scale)) : Nat}
  Wide.mul_left_sum(mass(context,a),mass(context,b),scale)

def same_holes(~C: Data,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~mass: @+context: C -> Digits.Number -> Nat,
  ~observe: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat,
  ~radix: C -> Nat,~sum: @+context: C -> @+a: Digits.Number -> @+b: Digits.Number -> {mass(context,each(radix(context),a,b)) == Nat.add(mass(context,a),mass(context,b)) : Nat},
  +context: C,+holes: Nat,+a: Digits.Number,+b: Digits.Number,+c: Digits.Number,+d: Digits.Number) ->
  {Laws.bin_score(~C,~mass,~observe,context,Weights.add_bin_with(~each,radix(context),holes,Weights.Bin{holes,a,b},Weights.Bin{holes,c,d})) ==
    Nat.add(Laws.bin_score(~C,~mass,~observe,context,Weights.Bin{holes,a,b}),Laws.bin_score(~C,~mass,~observe,context,Weights.Bin{holes,c,d})) : Nat}:
  +ev = observe(context,holes,False{})
  +od = observe(context,holes,True{})
  +first = Nat.mul(mass(context,each(radix(context),a,c)),ev)
  +second = Nat.mul(mass(context,each(radix(context),b,d)),od)
  +left_even = Nat.mul(mass(context,a),ev)
  +right_even = Nat.mul(mass(context,c),ev)
  +left_odd = Nat.mul(mass(context,b),od)
  +right_odd = Nat.mul(mass(context,d),od)
  %Equal.sym(Nat,first,Nat.add(left_even,right_even),term_exact(~C,~each,~mass,~radix,~sum,context,a,c,ev)) :
    {Nat.add(_,second) == Nat.add(Nat.add(left_even,left_odd),Nat.add(right_even,right_odd)) : Nat}
  %Equal.sym(Nat,second,Nat.add(left_odd,right_odd),term_exact(~C,~each,~mass,~radix,~sum,context,b,d,od)) :
    {Nat.add(Nat.add(left_even,right_even),_) == Nat.add(Nat.add(left_even,left_odd),Nat.add(right_even,right_odd)) : Nat}
  A.regroup(left_even,right_even,left_odd,right_odd)

def Laws.codec_roof_merge_observation(C,each,mass,observe,radix,sum,context,left,right):
  Fold.merge_fold(~C,~each,~radix,~Laws.bin_score(~C,~mass,~observe),~same_holes(~C,~each,~mass,~observe,~radix,~sum),
    context,left,right)
