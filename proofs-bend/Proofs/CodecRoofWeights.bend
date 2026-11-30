import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ./Arithmetic.bend as A
import ./CodecDigits.bend as Add
import ./CodecDigitsLaws.bend as Numbers
import ./CodecRoofBinFold.bend as Fold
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

type Selection<-C: Data> is Data:
  Select{scheme: C,holes: Nat,odd: Bool}

def selected_base(~C: Data,~radix: C -> Nat,selection: Selection<C>) -> Nat:
  Select{scheme,_,_} = selection
  radix(scheme)

def selected_bin(~C: Data,~radix: C -> Nat,~mass: @+base: Nat -> Digits.Number -> Nat,+selection: Selection<C>,+bin: Weights.Bin) -> Nat:
  Select{scheme,holes,odd} = selection
  Laws.coefficient_mass(~mass,radix(scheme),holes,odd,bin)

def selected_join(~C: Data,~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,
  ~radix: C -> Nat,~mass: @+base: Nat -> Digits.Number -> Nat,
  ~sum: @+index: C -> @+a: Digits.Number -> @+b: Digits.Number ->
    {mass(radix(index),each(radix(index),a,b)) == Nat.add(mass(radix(index),a),mass(radix(index),b)) : Nat},
  +selection: Selection<C>,+label: Nat,+a: Digits.Number,+b: Digits.Number,+c: Digits.Number,+d: Digits.Number) ->
  {selected_bin(~C,~radix,~mass,selection,
      Weights.add_bin_with(~each,selected_base(~C,~radix,selection),label,Weights.Bin{label,a,b},Weights.Bin{label,c,d})) ==
    Nat.add(selected_bin(~C,~radix,~mass,selection,Weights.Bin{label,a,b}),
      selected_bin(~C,~radix,~mass,selection,Weights.Bin{label,c,d})) : Nat}:
  Select{scheme,holes,odd} = selection
  digit_pair(~C,~each,~mass,~radix,~sum,scheme,odd,holes,label,a,b,c,d)

def selection_total(~C: Data,~radix: C -> Nat,~mass: @+base: Nat -> Digits.Number -> Nat,
  +scheme: C,+holes: Nat,+odd: Bool,+bins: +List<Weights.Bin>) ->
  {Fold.fold(~Selection<C>,~selected_bin(~C,~radix,~mass),Select{scheme,holes,odd},bins) ==
    Laws.total_mass(~mass,radix(scheme),holes,odd,bins) : Nat}:
  match bins:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +first = Laws.coefficient_mass(~mass,radix(scheme),holes,odd,head)
      Equal.cong(Nat,Nat,n => Nat.add(first,n),
        Fold.fold(~Selection<C>,~selected_bin(~C,~radix,~mass),Select{scheme,holes,odd},tail),
        Laws.total_mass(~mass,radix(scheme),holes,odd,tail),selection_total(~C,~radix,~mass,scheme,holes,odd,tail))

def Laws.codec_roof_weights_merge_mass(C,each,mass,radix,sum,index,holes,odd,left,right):
  +merged = Weights.merge_with(~each,left,right,radix(index))
  +a = Laws.total_mass(~mass,radix(index),holes,odd,left)
  +b = Laws.total_mass(~mass,radix(index),holes,odd,right)
  %selection_total(~C,~radix,~mass,index,holes,odd,merged) : {_ == Nat.add(a,b) : Nat}
  %selection_total(~C,~radix,~mass,index,holes,odd,left) :
    {Fold.fold(~Selection<C>,~selected_bin(~C,~radix,~mass),Select{index,holes,odd},merged) == Nat.add(_,b) : Nat}
  %selection_total(~C,~radix,~mass,index,holes,odd,right) :
    {Fold.fold(~Selection<C>,~selected_bin(~C,~radix,~mass),Select{index,holes,odd},merged) ==
      Nat.add(Fold.fold(~Selection<C>,~selected_bin(~C,~radix,~mass),Select{index,holes,odd},left),_) : Nat}
  Fold.merge_fold(~Selection<C>,~each,~selected_base(~C,~radix),~selected_bin(~C,~radix,~mass),~selected_join(~C,~each,~radix,~mass,~sum),
    Select{index,holes,odd},left,right)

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
