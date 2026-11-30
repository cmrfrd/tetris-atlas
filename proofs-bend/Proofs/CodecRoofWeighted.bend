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

def scale_zero(n: Nat) -> {Nat.mul(n,0n) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n+k: scale_zero(k)

def zero_pair(+head: Nat,+tail: Nat) -> {Nat.add(Nat.mul(head,0n),Nat.mul(tail,0n)) == 0n : Nat}:
  Equal.trans(Nat,Nat.add(Nat.mul(head,0n),Nat.mul(tail,0n)),Nat.mul(tail,0n),0n,
    Equal.cong(Nat,Nat,n => Nat.add(n,Nat.mul(tail,0n)),Nat.mul(head,0n),0n,scale_zero(head)),
    scale_zero(tail))

def score_pair(~C: Data,~mass: @+context: C -> Digits.Number -> Nat,
  ~observe: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat,
  admitted: Bool,flip: Bool,+context: C,+holes: Nat,+even: Digits.Number,+odd: Digits.Number) ->
  {Bool.pick(Nat,admitted,Laws.pair(~C,~mass,~observe,context,holes,flip,even,odd),0n) ==
    Nat.add(Nat.mul(mass(context,even),Bool.pick(Nat,admitted,observe(context,holes,Bool.xor(flip,False{})),0n)),
      Nat.mul(mass(context,odd),Bool.pick(Nat,admitted,observe(context,holes,Bool.xor(flip,True{})),0n))) : Nat}:
  match admitted flip:
    case False{} _:
      +a = mass(context,even)
      +b = mass(context,odd)
      Equal.sym(Nat,Nat.add(Nat.mul(a,0n),Nat.mul(b,0n)),0n,zero_pair(a,b))
    case True{} False{}: {==}
    case True{} True{}: {==}

def Laws.codec_roof_shift_observation(C,mass,observe,context,extra,flip,cap,bins):
  match bins:
    case Nil{}: {==}
    case Con{Weights.Bin{+holes,+even,+odd},+tail}:
      +next = Nat.add(holes,extra)
      +admitted = Nat.is_le(next,cap)
      +head = Bool.pick(Nat,admitted,Laws.pair(~C,~mass,~observe,context,next,flip,even,odd),0n)
      +earlier = Laws.bin_score(~C,~mass,~Laws.prior_score(~C,~observe,extra,flip,cap),context,Weights.Bin{holes,even,odd})
      +shifted = Weights.shift(tail,extra,flip,cap)
      +rest = Laws.weight(~C,~mass,~observe,context,shifted)
      +prior = Laws.pullback(~C,~mass,~observe,context,extra,flip,cap,tail)
      Equal.trans(Nat,Laws.weight(~C,~mass,~observe,context,Weights.shift(bins,extra,flip,cap)),
        Nat.add(head,rest),Nat.add(earlier,prior),
        prefix_weight(~C,~mass,~observe,context,admitted,flip,next,even,odd,shifted),
        Equal.trans(Nat,Nat.add(head,rest),Nat.add(earlier,rest),Nat.add(earlier,prior),
          Equal.cong(Nat,Nat,n => Nat.add(n,rest),head,earlier,score_pair(~C,~mass,~observe,admitted,flip,context,next,even,odd)),
          Equal.cong(Nat,Nat,n => Nat.add(earlier,n),rest,prior,
            Laws.codec_roof_shift_observation(~C,~mass,~observe,context,extra,flip,cap,tail))))

def add_bin_scores(~C: Data,~mass: @+context: C -> Digits.Number -> Nat,
  ~left: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat,
  ~right: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat,
  +context: C,+holes: Nat,+even: Digits.Number,+odd: Digits.Number) ->
  {Laws.bin_score(~C,~mass,~Laws.add_scores(~C,~left,~right),context,Weights.Bin{holes,even,odd}) ==
    Nat.add(Laws.bin_score(~C,~mass,~left,context,Weights.Bin{holes,even,odd}),
      Laws.bin_score(~C,~mass,~right,context,Weights.Bin{holes,even,odd})) : Nat}:
  +e = mass(context,even)
  +o = mass(context,odd)
  +a = left(context,holes,False{})
  +b = right(context,holes,False{})
  +c = left(context,holes,True{})
  +d = right(context,holes,True{})
  %Equal.sym(Nat,Nat.mul(e,Nat.add(a,b)),Nat.add(Nat.mul(e,a),Nat.mul(e,b)),Wide.mul_right_sum(e,a,b)) :
    {Nat.add(_,Nat.mul(o,Nat.add(c,d))) == Nat.add(Nat.add(Nat.mul(e,a),Nat.mul(o,c)),Nat.add(Nat.mul(e,b),Nat.mul(o,d))) : Nat}
  %Equal.sym(Nat,Nat.mul(o,Nat.add(c,d)),Nat.add(Nat.mul(o,c),Nat.mul(o,d)),Wide.mul_right_sum(o,c,d)) :
    {Nat.add(Nat.add(Nat.mul(e,a),Nat.mul(e,b)),_) == Nat.add(Nat.add(Nat.mul(e,a),Nat.mul(o,c)),Nat.add(Nat.mul(e,b),Nat.mul(o,d))) : Nat}
  A.regroup(Nat.mul(e,a),Nat.mul(e,b),Nat.mul(o,c),Nat.mul(o,d))

def Laws.codec_roof_add_scores(C,mass,left,right,context,bins):
  match bins:
    case Nil{}: {==}
    case Con{Weights.Bin{+holes,+even,+odd},+tail}:
      +bin : Weights.Bin = Weights.Bin{holes,even,odd}
      +a = Laws.bin_score(~C,~mass,~left,context,bin)
      +b = Laws.bin_score(~C,~mass,~right,context,bin)
      +c = Laws.weight(~C,~mass,~left,context,tail)
      +d = Laws.weight(~C,~mass,~right,context,tail)
      +head = Laws.bin_score(~C,~mass,~Laws.add_scores(~C,~left,~right),context,bin)
      +rest = Laws.weight(~C,~mass,~Laws.add_scores(~C,~left,~right),context,tail)
      %Equal.sym(Nat,head,Nat.add(a,b),add_bin_scores(~C,~mass,~left,~right,context,holes,even,odd)) :
        {Nat.add(_,rest) == Nat.add(Nat.add(a,c),Nat.add(b,d)) : Nat}
      %Equal.sym(Nat,rest,Nat.add(c,d),Laws.codec_roof_add_scores(~C,~mass,~left,~right,context,tail)) :
        {Nat.add(Nat.add(a,b),_) == Nat.add(Nat.add(a,c),Nat.add(b,d)) : Nat}
      A.regroup(a,b,c,d)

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

def Laws.codec_roof_weight_context(C,D,move,mass,score,context,bins):
  match bins:
    case Nil{}: {==}
    case Con{Weights.Bin{+holes,+even,+odd},+tail}:
      +head = Laws.bin_score(~D,~mass,~score,move(context),Weights.Bin{holes,even,odd})
      Equal.cong(Nat,Nat,n => Nat.add(head,n),
        Laws.weight(~C,~(c => mass(move(c))),~(c => h => o => score(move(c),h,o)),context,tail),
        Laws.weight(~D,~mass,~score,move(context),tail),
        Laws.codec_roof_weight_context(~C,~D,~move,~mass,~score,context,tail))

def Laws.codec_roof_zero_score(C,mass,context,bins):
  match bins:
    case Nil{}: {==}
    case Con{Weights.Bin{_,+even,+odd},+tail}:
      +head = Nat.add(Nat.mul(mass(context,even),0n),Nat.mul(mass(context,odd),0n))
      +rest = Laws.weight(~C,~mass,~(_ => _ => _ => 0n),context,tail)
      Equal.trans(Nat,Nat.add(head,rest),rest,0n,
        Equal.cong(Nat,Nat,n => Nat.add(n,rest),head,0n,zero_pair(mass(context,even),mass(context,odd))),
        Laws.codec_roof_zero_score(~C,~mass,context,tail))

def Laws.codec_roof_sum_scores(C,T,mass,score,items,context,bins):
  match items:
    case Nil{}: Laws.codec_roof_zero_score(~C,~mass,context,bins)
    case Con{+head,+tail}:
      +first = Laws.weight(~C,~mass,~(c => h => o => score(c,head,h,o)),context,bins)
      +rest = Laws.weight(~C,~mass,~Laws.sum_scores(~C,~T,~score,tail),context,bins)
      +total = Laws.score_totals(~C,~T,~mass,~score,tail,context,bins)
      Equal.trans(Nat,Laws.weight(~C,~mass,~Laws.sum_scores(~C,~T,~score,items),context,bins),
        Nat.add(first,rest),Nat.add(first,total),
        Laws.codec_roof_add_scores(~C,~mass,~(c => h => o => score(c,head,h,o)),~Laws.sum_scores(~C,~T,~score,tail),context,bins),
        Equal.cong(Nat,Nat,n => Nat.add(first,n),rest,total,Laws.codec_roof_sum_scores(~C,~T,~mass,~score,tail,context,bins)))

def equal_scores(+even: Nat,+odd: Nat,+a: Nat,+b: Nat,+c: Nat,+d: Nat,
  first: {a == c : Nat},second: {b == d : Nat}) ->
  {Nat.add(Nat.mul(even,a),Nat.mul(odd,b)) == Nat.add(Nat.mul(even,c),Nat.mul(odd,d)) : Nat}:
  Equal.trans(Nat,Nat.add(Nat.mul(even,a),Nat.mul(odd,b)),Nat.add(Nat.mul(even,c),Nat.mul(odd,b)),
    Nat.add(Nat.mul(even,c),Nat.mul(odd,d)),
    Equal.cong(Nat,Nat,n => Nat.add(Nat.mul(even,n),Nat.mul(odd,b)),a,c,first),
    Equal.cong(Nat,Nat,n => Nat.add(Nat.mul(even,c),Nat.mul(odd,n)),b,d,second))

def Laws.codec_roof_weight_scores_agree(C,D,mass,left,right,source,target,agree,bins):
  match bins:
    case Nil{}: {==}
    case Con{Weights.Bin{+holes,+even,+odd},+rest}:
      +a = Laws.bin_score(~C,~(_ => mass),~left,source,Weights.Bin{holes,even,odd})
      +b = Laws.bin_score(~D,~(_ => mass),~right,target,Weights.Bin{holes,even,odd})
      +lo = Laws.weight(~C,~(_ => mass),~left,source,rest)
      +hi = Laws.weight(~D,~(_ => mass),~right,target,rest)
      Equal.trans(Nat,Nat.add(a,lo),Nat.add(b,lo),Nat.add(b,hi),
        Equal.cong(Nat,Nat,n => Nat.add(n,lo),a,b,equal_scores(mass(even),mass(odd),
          left(source,holes,False{}),left(source,holes,True{}),right(target,holes,False{}),right(target,holes,True{}),
          agree(holes,False{}),agree(holes,True{}))),
        Equal.cong(Nat,Nat,n => Nat.add(b,n),lo,hi,Laws.codec_roof_weight_scores_agree(~C,~D,~mass,~left,~right,~source,~target,~agree,rest)))
