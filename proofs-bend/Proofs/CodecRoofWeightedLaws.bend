import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofBinFold.bend as Fold

# 153. Weighted observations of a sparse roof spectrum

def pair(~C: Data,~mass: @+context: C -> Digits.Number -> Nat,~observe: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat,
  +context: C,+holes: Nat,+flip: Bool,+even: Digits.Number,+odd: Digits.Number) -> Nat:
  Nat.add(Nat.mul(mass(context,even),observe(context,holes,flip)),
    Nat.mul(mass(context,odd),observe(context,holes,Bool.not(flip))))

def bin_score(~C: Data,~mass: @+context: C -> Digits.Number -> Nat,
  ~observe: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat,+context: C,+bin: Weights.Bin) -> Nat:
  Weights.Bin{holes,even,odd} = bin
  pair(~C,~mass,~observe,context,holes,False{},even,odd)

def weight(~C: Data,~mass: @+context: C -> Digits.Number -> Nat,
  ~observe: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat,+context: C,bins: +List<Weights.Bin>) -> Nat:
  Fold.fold(~C,~bin_score(~C,~mass,~observe),context,bins)

def pullback(~C: Data,~mass: @+context: C -> Digits.Number -> Nat,~observe: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat,
  +context: C,+extra: Nat,+flip: Bool,+cap: Nat,bins: +List<Weights.Bin>) -> Nat:
  match bins:
    case Nil{}: 0n
    case Con{Weights.Bin{holes,even,odd},tail}:
      +next = Nat.add(holes,extra)
      Nat.add(Bool.pick(Nat,Nat.is_le(next,cap),pair(~C,~mass,~observe,context,next,flip,even,odd),0n),
        pullback(~C,~mass,~observe,context,extra,flip,cap,tail))

# Guarantees: an arbitrary label-weighted sum after the actual shift equals its pullback on the original coefficients.
# Why it matters: a whole stage can use continuation counts as the weights.
law codec_roof_shift_observation:
  for ~C: Data
  for ~mass: @+context: C -> Digits.Number -> Nat
  for ~observe: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat
  for +context: C
  for +extra: Nat
  for +flip: Bool
  for +cap: Nat
  for +bins: +List<Weights.Bin>
  {weight(~C,~mass,~observe,context,Weights.shift(bins,extra,flip,cap)) ==
    pullback(~C,~mass,~observe,context,extra,flip,cap,bins) : Nat}

# Guarantees: a sparse weighted observation is additive under the actual merge when the digit operation is additive.
# Why it matters: merging histories with equal geometry preserves any later continuation-weighted count.
law codec_roof_merge_observation:
  for ~C: Data
  for ~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number
  for ~mass: @+context: C -> Digits.Number -> Nat
  for ~observe: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat
  for ~radix: C -> Nat
  for ~sum: @+context: C -> @+a: Digits.Number -> @+b: Digits.Number ->
    {mass(context,each(radix(context),a,b)) == Nat.add(mass(context,a),mass(context,b)) : Nat}
  for +context: C
  for +left: +List<Weights.Bin>
  for +right: +List<Weights.Bin>
  {weight(~C,~mass,~observe,context,Weights.merge_with(~each,left,right,radix(context))) ==
    Nat.add(weight(~C,~mass,~observe,context,left),weight(~C,~mass,~observe,context,right)) : Nat}
