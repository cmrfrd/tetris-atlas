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

def prior_score(~C: Data,~observe: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat,
  +extra: Nat,+flip: Bool,+cap: Nat,+context: C,+holes: Nat,+odd: Bool) -> Nat:
  +next = Nat.add(holes,extra)
  Bool.pick(Nat,Nat.is_le(next,cap),observe(context,next,Bool.xor(flip,odd)),0n)

def pullback(~C: Data,~mass: @+context: C -> Digits.Number -> Nat,~observe: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat,
  +context: C,+extra: Nat,+flip: Bool,+cap: Nat,bins: +List<Weights.Bin>) -> Nat:
  weight(~C,~mass,~prior_score(~C,~observe,extra,flip,cap),context,bins)

# Guarantees: an arbitrary weighted sum after the actual shift equals the original bins weighted by the capped predecessor score.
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

def add_scores(~C: Data,
  ~left: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat,
  ~right: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat,
  +context: C,+holes: Nat,+odd: Bool) -> Nat:
  Nat.add(left(context,holes,odd),right(context,holes,odd))

# Guarantees: scoring the source with the sum of two continuation scores adds their weighted counts exactly.
# Why it matters: choices can be combined before the source layer is observed.
law codec_roof_add_scores:
  for ~C: Data
  for ~mass: @+context: C -> Digits.Number -> Nat
  for ~left: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat
  for ~right: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat
  for +context: C
  for +bins: +List<Weights.Bin>
  {weight(~C,~mass,~add_scores(~C,~left,~right),context,bins) ==
    Nat.add(weight(~C,~mass,~left,context,bins),weight(~C,~mass,~right,context,bins)) : Nat}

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

# Guarantees: translating the context for both functions preserves the weighted fold.
# Why it matters: every byte can bring its destination score back to the same source context.
law codec_roof_weight_context:
  for ~C: Data
  for ~D: Data
  for ~move: @+context: C -> D
  for ~mass: @+context: D -> Digits.Number -> Nat
  for ~score: @+context: D -> @+holes: Nat -> @+odd: Bool -> Nat
  for +context: C
  for +bins: +List<Weights.Bin>
  {weight(~C,~(c => mass(move(c))),~(c => h => o => score(move(c),h,o)),context,bins) ==
    weight(~D,~mass,~score,move(context),bins) : Nat}

# Guarantees: a zero label score gives a zero weighted fold.
# Why it matters: a blocked byte or an empty stage contributes zero from every source.
law codec_roof_zero_score:
  for ~C: Data
  for ~mass: @+context: C -> Digits.Number -> Nat
  for +context: C
  for +bins: +List<Weights.Bin>
  {weight(~C,~mass,~(_ => _ => _ => 0n),context,bins) == 0n : Nat}

def sum_scores(~C: Data,~T: Data,~score: @+context: C -> @+item: T -> @+holes: Nat -> @+odd: Bool -> Nat,
  items: +List<T>) -> @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat:
  match items:
    case Nil{}: _ => _ => _ => 0n
    case Con{head,tail}: add_scores(~C,~(c => h => o => score(c,head,h,o)),~sum_scores(~C,~T,~score,tail))

def score_totals(~C: Data,~T: Data,~mass: @+context: C -> Digits.Number -> Nat,
  ~score: @+context: C -> @+item: T -> @+holes: Nat -> @+odd: Bool -> Nat,
  items: +List<T>,+context: C,+bins: +List<Weights.Bin>) -> Nat:
  match items:
    case Nil{}: 0n
    case Con{head,tail}:
      Nat.add(weight(~C,~mass,~(c => h => o => score(c,head,h,o)),context,bins),
        score_totals(~C,~T,~mass,~score,tail,context,bins))

# Guarantees: summing label scores before observing the bins gives the sum of their individual observations.
# Why it matters: the stage can combine any finite collection of admitted choices into one source score.
law codec_roof_sum_scores:
  for ~C: Data
  for ~T: Data
  for ~mass: @+context: C -> Digits.Number -> Nat
  for ~score: @+context: C -> @+item: T -> @+holes: Nat -> @+odd: Bool -> Nat
  for +items: +List<T>
  for +context: C
  for +bins: +List<Weights.Bin>
  {weight(~C,~mass,~sum_scores(~C,~T,~score,items),context,bins) ==
    score_totals(~C,~T,~mass,~score,items,context,bins) : Nat}

# Guarantees: equal label scores give equal weighted folds even when their context types differ.
# Why it matters: the byte fold and the layer observer can share a continuation score without changing stored masses.
law codec_roof_weight_scores_agree:
  for ~C: Data
  for ~D: Data
  for ~mass: Digits.Number -> Nat
  for ~left: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat
  for ~right: @+context: D -> @+holes: Nat -> @+odd: Bool -> Nat
  for ~source: C
  for ~target: D
  for ~agree: @+holes: Nat -> @+odd: Bool -> {left(source,holes,odd) == right(target,holes,odd) : Nat}
  for +bins: +List<Weights.Bin>
  {weight(~C,~(_ => mass),~left,source,bins) == weight(~D,~(_ => mass),~right,target,bins) : Nat}
