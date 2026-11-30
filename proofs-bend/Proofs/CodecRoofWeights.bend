import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ./Arithmetic.bend as A
import ./CodecDigits.bend as Add
import ./CodecDigitsLaws.bend as Numbers
import ./CodecRoofBandDecision.bend as Band
import ./CodecRoofWeightsLaws.bend as Laws

def Laws.codec_roof_weights_mass_congr(left,right,base,other,same,holes,odd,bins):
  match bins:
    case Nil{}: {==}
    case Con{Weights.Bin{+n,+even,+uneven},+rest}:
      +value = Bool.pick(Digits.Number,odd,uneven,even)
      +fits = Nat.is_eq(n,holes)
      +a = Bool.pick(Nat,fits,left(base,value),0n)
      +b = Bool.pick(Nat,fits,right(other,value),0n)
      +tail = Laws.total_mass(~left,base,holes,odd,rest)
      +next_tail = Laws.total_mass(~right,other,holes,odd,rest)
      Equal.trans(Nat,Nat.add(a,tail),Nat.add(b,tail),Nat.add(b,next_tail),
        Equal.cong(Nat,Nat, x => Nat.add(Bool.pick(Nat,fits,x,0n),tail),left(base,value),right(other,value),same(value)),
        Equal.cong(Nat,Nat, x => Nat.add(b,x),tail,next_tail,
          Laws.codec_roof_weights_mass_congr(~left,~right,~base,~other,~same,holes,odd,rest)))

def gated_sum(fits: Bool, +a: Nat, +b: Nat, +sum: Nat, +exact: {sum == Nat.add(a,b) : Nat}) ->
  {Bool.pick(Nat, fits, sum, 0n) == Nat.add(Bool.pick(Nat, fits, a, 0n), Bool.pick(Nat, fits, b, 0n)) : Nat}:
  match fits:
    case False{}: {==}
    case True{}: exact

def digit_pair(~C: Data,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~mass: @+base: Nat -> Digits.Number -> Nat,
  ~radix: C -> Nat,~sum: @+index: C -> @+a: Digits.Number -> @+b: Digits.Number ->
    {mass(radix(index),each(radix(index),a,b)) == Nat.add(mass(radix(index),a),mass(radix(index),b)) : Nat},
  +index: C, odd: Bool, +holes: Nat, +n: Nat,
  +a: Digits.Number, +b: Digits.Number, +c: Digits.Number, +d: Digits.Number) ->
  {Laws.coefficient_mass(~mass,radix(index), holes, odd, Weights.add_bin_with(~each,radix(index), n, Weights.Bin{n,a,b}, Weights.Bin{n,c,d})) ==
    Nat.add(Laws.coefficient_mass(~mass,radix(index), holes, odd, Weights.Bin{n,a,b}),
      Laws.coefficient_mass(~mass,radix(index), holes, odd, Weights.Bin{n,c,d})) : Nat}:
  match odd:
    case False{}:
      gated_sum(Nat.is_eq(n, holes), mass(radix(index),a), mass(radix(index),c),
        mass(radix(index),each(radix(index), a, c)), sum(index,a,c))
    case True{}:
      gated_sum(Nat.is_eq(n, holes), mass(radix(index),b), mass(radix(index),d),
        mass(radix(index),each(radix(index), b, d)), sum(index,b,d))

def equal_holes(~C: Data,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~mass: @+base: Nat -> Digits.Number -> Nat,
  ~radix: C -> Nat,~sum: @+index: C -> @+a: Digits.Number -> @+b: Digits.Number ->
    {mass(radix(index),each(radix(index),a,b)) == Nat.add(mass(radix(index),a),mass(radix(index),b)) : Nat},
  +index: C, +holes: Nat, +odd: Bool, +n: Nat, +m: Nat,
  +a: Digits.Number, +b: Digits.Number, +c: Digits.Number, +d: Digits.Number, same: {n == m : Nat}) ->
  {Laws.coefficient_mass(~mass,radix(index), holes, odd, Weights.add_bin_with(~each,radix(index), n, Weights.Bin{n,a,b}, Weights.Bin{m,c,d})) ==
    Nat.add(Laws.coefficient_mass(~mass,radix(index), holes, odd, Weights.Bin{n,a,b}),
      Laws.coefficient_mass(~mass,radix(index), holes, odd, Weights.Bin{m,c,d})) : Nat}:
  +first = Laws.coefficient_mass(~mass,radix(index), holes, odd, Weights.Bin{n,a,b})
  +second = Laws.coefficient_mass(~mass,radix(index), holes, odd, Weights.Bin{n,c,d})
  +other = Laws.coefficient_mass(~mass,radix(index), holes, odd, Weights.Bin{m,c,d})
  +joined = Laws.coefficient_mass(~mass,radix(index), holes, odd, Weights.add_bin_with(~each,radix(index), n, Weights.Bin{n,a,b}, Weights.Bin{m,c,d}))
  Equal.trans(Nat, joined, Nat.add(first,second), Nat.add(first,other),
    digit_pair(~C,~each,~mass,~radix,~sum,index,odd,holes,n,a,b,c,d),
    Equal.cong(Nat, Nat, k => Nat.add(first,Laws.coefficient_mass(~mass,radix(index), holes, odd, Weights.Bin{k,c,d})), n,m,same))

def merge_step(~C: Data,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~mass: @+base: Nat -> Digits.Number -> Nat,
  ~radix: C -> Nat,~sum: @+index: C -> @+a: Digits.Number -> @+b: Digits.Number ->
    {mass(radix(index),each(radix(index),a,b)) == Nat.add(mass(radix(index),a),mass(radix(index),b)) : Nat},
  +index: C, +order: Cmp, +holes: Nat, +odd: Bool,
  +n: Nat, +m: Nat, +x: Digits.Number, +y: Digits.Number, +u: Digits.Number, +v: Digits.Number,
  +ls: +List<Weights.Bin>, +rs: +List<Weights.Bin>,
  +take_l: +List<Weights.Bin>, +take_both: +List<Weights.Bin>, +take_r: +List<Weights.Bin>,
  +cmp: {Nat.cmp(n,m) == order : Cmp},
  l_ok: {Laws.total_mass(~mass,radix(index), holes, odd, take_l) == Nat.add(Laws.total_mass(~mass,radix(index), holes, odd, ls), Laws.total_mass(~mass,radix(index), holes, odd, Con{Weights.Bin{m,u,v},rs})) : Nat},
  both_ok: {Laws.total_mass(~mass,radix(index), holes, odd, take_both) == Nat.add(Laws.total_mass(~mass,radix(index), holes, odd, ls), Laws.total_mass(~mass,radix(index), holes, odd, rs)) : Nat},
  r_ok: {Laws.total_mass(~mass,radix(index), holes, odd, take_r) == Nat.add(Laws.total_mass(~mass,radix(index), holes, odd, Con{Weights.Bin{n,x,y},ls}), Laws.total_mass(~mass,radix(index), holes, odd, rs)) : Nat}) ->
  {Laws.total_mass(~mass,radix(index), holes, odd, Weights.merge_head_with(~each,order,radix(index), n, Weights.Bin{n,x,y}, Weights.Bin{m,u,v},
      _ => take_l, _ => take_both, _ => take_r)) ==
    Nat.add(Laws.total_mass(~mass,radix(index), holes, odd, Con{Weights.Bin{n,x,y},ls}), Laws.total_mass(~mass,radix(index), holes, odd, Con{Weights.Bin{m,u,v},rs})) : Nat}:
  match order:
    case LT{}:
      +a = Laws.coefficient_mass(~mass,radix(index), holes, odd, Weights.Bin{n,x,y})
      +b = Laws.total_mass(~mass,radix(index), holes, odd, ls)
      +c = Laws.total_mass(~mass,radix(index), holes, odd, Con{Weights.Bin{m,u,v},rs})
      Equal.trans(Nat, Nat.add(a, Laws.total_mass(~mass,radix(index),holes,odd,take_l)), Nat.add(a,Nat.add(b,c)), Nat.add(Nat.add(a,b),c),
        Equal.cong(Nat,Nat, n => Nat.add(a,n), Laws.total_mass(~mass,radix(index),holes,odd,take_l), Nat.add(b,c), l_ok),
        Equal.sym(Nat, Nat.add(Nat.add(a,b),c), Nat.add(a,Nat.add(b,c)), A.add_assoc(a,b,c)))
    case GT{}:
      +a = Laws.total_mass(~mass,radix(index), holes, odd, Con{Weights.Bin{n,x,y},ls})
      +b = Laws.coefficient_mass(~mass,radix(index), holes, odd, Weights.Bin{m,u,v})
      +c = Laws.total_mass(~mass,radix(index), holes, odd, rs)
      Equal.trans(Nat, Nat.add(b, Laws.total_mass(~mass,radix(index),holes,odd,take_r)), Nat.add(b,Nat.add(a,c)), Nat.add(a,Nat.add(b,c)),
        Equal.cong(Nat,Nat, n => Nat.add(b,n), Laws.total_mass(~mass,radix(index),holes,odd,take_r), Nat.add(a,c), r_ok),
        A.add_swap(b,a,c))
    case EQ{}:
      +same = Band.eq_nat_sound(n,m,Equal.cong(Cmp,Bool,order => Cmp.is_eq(order),Nat.cmp(n,m),EQ{},cmp))
      +a = Laws.coefficient_mass(~mass,radix(index), holes, odd, Weights.Bin{n,x,y})
      +b = Laws.coefficient_mass(~mass,radix(index), holes, odd, Weights.Bin{m,u,v})
      +c = Laws.total_mass(~mass,radix(index), holes, odd, ls)
      +d = Laws.total_mass(~mass,radix(index), holes, odd, rs)
      +joined = Laws.coefficient_mass(~mass,radix(index), holes, odd, Weights.add_bin_with(~each,radix(index),n,Weights.Bin{n,x,y},Weights.Bin{m,u,v}))
      +tail = Laws.total_mass(~mass,radix(index), holes, odd, take_both)
      Equal.trans(Nat, Nat.add(joined,tail), Nat.add(Nat.add(a,b),Nat.add(c,d)), Nat.add(Nat.add(a,c),Nat.add(b,d)),
        Equal.trans(Nat, Nat.add(joined,tail), Nat.add(joined,Nat.add(c,d)), Nat.add(Nat.add(a,b),Nat.add(c,d)),
          Equal.cong(Nat,Nat, n => Nat.add(joined,n), tail, Nat.add(c,d), both_ok),
          Equal.cong(Nat,Nat, n => Nat.add(n,Nat.add(c,d)), joined, Nat.add(a,b),
            equal_holes(~C,~each,~mass,~radix,~sum,index, holes, odd, n, m, x, y, u, v, same))),
        A.regroup(a,b,c,d))

def Laws.codec_roof_weights_merge_mass(C,each,mass,radix,sum,index,holes,odd,left,right):
  match left right:
    case Nil{} Nil{}: {==}
    case Nil{} Con{_,_}: {==}
    case Con{_,_} Nil{}: Equal.sym(Nat, Nat.add(Laws.total_mass(~mass,radix(index),holes,odd,left),0n), Laws.total_mass(~mass,radix(index),holes,odd,left),
      A.add_zero(Laws.total_mass(~mass,radix(index),holes,odd,left)))
    case Con{Weights.Bin{+n,+a,+b},+ls} Con{Weights.Bin{+m,+c,+d},+rs}:
      merge_step(~C,~each,~mass,~radix,~sum,index,Nat.cmp(n,m), holes, odd, n, m, a, b, c, d, ls, rs,
        Weights.merge_with(~each,ls,right,radix(index)), Weights.merge_with(~each,ls,rs,radix(index)), Weights.merge_with(~each,left,rs,radix(index)), {==},
        Laws.codec_roof_weights_merge_mass(~C,~each,~mass,~radix,~sum,index,holes,odd,ls,right),
        Laws.codec_roof_weights_merge_mass(~C,~each,~mass,~radix,~sum,index,holes,odd,ls,rs),
        Laws.codec_roof_weights_merge_mass(~C,~each,~mass,~radix,~sum,index,holes,odd,left,rs))

def Laws.codec_roof_weights_merge_exact(quota, holes, odd, left, right):
  Laws.codec_roof_weights_merge_mass(~Nat,~Digits.add_at,~Numbers.value,~(n => 1n+n),~Numbers.codec_digits_add_exact,quota,holes,odd,left,right)

def flipped(+flip: Bool, +odd: Bool, +base: Nat, +wanted: Nat, +holes: Nat, +a: Digits.Number, +b: Digits.Number) ->
  {Laws.coefficient(base,wanted,odd,Weights.shift_one(flip,holes,a,b)) ==
    Laws.coefficient(base,wanted,Bool.xor(flip,odd),Weights.Bin{holes,a,b}) : Nat}:
  match flip odd:
    case False{} _: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def shift_step(+fits: Bool, +base: Nat, +wanted: Nat, +odd: Bool, +flip: Bool, +holes: Nat,
  +a: Digits.Number, +b: Digits.Number, +tail: +List<Weights.Bin>) ->
  {Laws.total(base,wanted,odd,Weights.prepend_if(fits, Weights.shift_one(flip,holes,a,b), tail)) ==
    Nat.add(Bool.pick(Nat,fits,Laws.coefficient(base,wanted,Bool.xor(flip,odd),Weights.Bin{holes,a,b}),0n),
      Laws.total(base,wanted,odd,tail)) : Nat}:
  match fits:
    case False{}: {==}
    case True{}:
      Equal.cong(Nat,Nat, n => Nat.add(n,Laws.total(base,wanted,odd,tail)),
        Laws.coefficient(base,wanted,odd,Weights.shift_one(flip,holes,a,b)),
        Laws.coefficient(base,wanted,Bool.xor(flip,odd),Weights.Bin{holes,a,b}),
        flipped(flip,odd,base,wanted,holes,a,b))

def Laws.codec_roof_weights_shift_exact(base, wanted, odd, extra, flip, cap, bins):
  match bins:
    case Nil{}: {==}
    case Con{Weights.Bin{+holes,+a,+b}, +rest}:
      +new = Nat.add(holes, extra)
      +tail = Weights.shift(rest, extra, flip, cap)
      +head = Laws.moved(base, wanted, odd, extra, flip, cap, Weights.Bin{holes,a,b})
      +taken = Laws.total(base, wanted, odd, tail)
      +expected = Laws.moved_total(base, wanted, odd, extra, flip, cap, rest)
      Equal.trans(Nat, Laws.total(base,wanted,odd,Weights.shift(bins,extra,flip,cap)),
        Nat.add(head,taken), Nat.add(head,expected),
        shift_step(Nat.is_le(new,cap),base,wanted,odd,flip,new,a,b,tail),
        Equal.cong(Nat,Nat, n => Nat.add(head,n), taken, expected,
          Laws.codec_roof_weights_shift_exact(base,wanted,odd,extra,flip,cap,rest)))
