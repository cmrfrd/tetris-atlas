# Sparse coefficients by upper holes, with both occupied-cell parities in
# one bin. Keys in the counter carry only geometry and row observations.
import Base
import ./CodecDigits.bend as Digits
import ./CodecRowSweep.bend as Sweep

type Bin is Data:
  Bin{holes: Nat, even: Digits.Number, odd: Digits.Number}

def seed() -> +List<Bin>:
  [Bin{0n, Digits.single(1n), Digits.NumberZero{}}]

def shift_one(odd: Bool, holes: Nat, even: Digits.Number, uneven: Digits.Number) -> Bin:
  match odd:
    case False{}: Bin{holes, even, uneven}
    case True{}: Bin{holes, uneven, even}

def prepend_if(fits: Bool, bin: Bin, tail: +List<Bin>) -> +List<Bin>:
  match fits:
    case False{}: tail
    case True{}: Con{bin, tail}

def shift(bins: +List<Bin>, +extra: Nat, +odd: Bool, +cap: Nat) -> +List<Bin>:
  match bins:
    case Nil{}: []
    case Con{Bin{holes, even, uneven}, rest}:
      +new = Nat.add(holes, extra)
      prepend_if(Nat.is_le(new, cap), shift_one(odd, new, even, uneven), shift(rest, extra, odd, cap))

def scale_list(~scale: Nat -> Digits.Number -> Digits.Number,+ways: Nat,bins: +List<Bin>) -> +List<Bin>:
  match bins:
    case Nil{}: []
    case Con{Bin{holes,even,odd},rest}:
      Con{Bin{holes,scale(ways,even),scale(ways,odd)},scale_list(~scale,ways,rest)}

def scale_bins(~scale: Nat -> Digits.Number -> Digits.Number,ways: Nat,bins: +List<Bin>) -> +List<Bin>:
  match ways:
    case 1n: bins
    case _: scale_list(~scale,ways,bins)

def scaled_bin(fits: Bool,+ways: Nat,odd: Bool,holes: Nat,even: Digits.Number,uneven: Digits.Number,
  tail: +List<Bin>) -> +List<Bin>:
  match fits:
    case False{}: tail
    case True{}:
      Con{shift_one(odd,holes,Digits.scale_weight(ways,even),Digits.scale_weight(ways,uneven)),tail}

def shift_scaled(+ways: Nat,bins: +List<Bin>,+extra: Nat,+odd: Bool,+cap: Nat) -> +List<Bin>:
  match bins:
    case Nil{}: []
    case Con{Bin{holes,even,uneven},rest}:
      +new = Nat.add(holes,extra)
      scaled_bin(Nat.is_le(new,cap),ways,odd,new,even,uneven,shift_scaled(ways,rest,extra,odd,cap))

def add_bin_with(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,
  +base: Nat, +holes: Nat, left: Bin, right: Bin) -> Bin:
  Bin{_, even, odd} = left
  Bin{_, more_even, more_odd} = right
  Bin{holes, each(base, even, more_even), each(base, odd, more_odd)}

def merge_head_with(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,
  order: Cmp, +base: Nat, +holes: Nat, left: Bin, right: Bin,
  take_left: Unit -> +List<Bin>, take_both: Unit -> +List<Bin>, take_right: Unit -> +List<Bin>) -> +List<Bin>:
  match order:
    case LT{}: Con{left, take_left(Unit{})}
    case EQ{}: Con{add_bin_with(~each, base, holes, left, right), take_both(Unit{})}
    case GT{}: Con{right, take_right(Unit{})}

def merge_with(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,
  +left: +List<Bin>, +right: +List<Bin>, +base: Nat) -> +List<Bin>:
  match left right:
    case Nil{} _: right
    case _ Nil{}: left
    case Con{Bin{+h, +a, +b}, +rest} Con{Bin{+k, +c, +d}, +tail}:
      merge_head_with(~each, Nat.cmp(h, k), base, h, Bin{h, a, b}, Bin{k, c, d},
        _ => merge_with(~each, rest, right, base),
        _ => merge_with(~each, rest, tail, base),
        _ => merge_with(~each, left, tail, base))

def add_bin(base: Nat, holes: Nat, left: Bin, right: Bin) -> Bin:
  add_bin_with(~Digits.add_at, base, holes, left, right)

def merge_head(order: Cmp, base: Nat, holes: Nat, left: Bin, right: Bin,
  take_left: Unit -> +List<Bin>, take_both: Unit -> +List<Bin>, take_right: Unit -> +List<Bin>) -> +List<Bin>:
  merge_head_with(~Digits.add_at, order, base, holes, left, right, take_left, take_both, take_right)

def merge_at(left: +List<Bin>, right: +List<Bin>, base: Nat) -> +List<Bin>:
  merge_with(~Digits.add_at, left, right, base)

# Keep the fixed radix inside digit addition so geometric support proofs
# can check the shared merge independently of the radix's size.
def native_add(_: Nat, left: Digits.Number, right: Digits.Number) -> Digits.Number:
  Digits.add(left, right)

def add(left: +List<Bin>, right: +List<Bin>) -> +List<Bin>:
  merge_with(~native_add, left, right, 0n)

def deposit_pair(~add: Digits.Number -> Digits.Number -> Digits.Number,
  +holes: Nat, even: Digits.Number, odd: Digits.Number, histogram: Array<Digits.Number>) -> Array<Digits.Number>:
  +index = U32.from_nat(Nat.mul(holes, 2n))
  updated = Sweep.add_mass(~Digits.Number, ~add, index, even, histogram)
  Sweep.add_mass(~Digits.Number, ~add, U32.add(index, 1), odd, updated)

def emit_with(~add: Digits.Number -> Digits.Number -> Digits.Number,
  bins: +List<Bin>, histogram: Array<Digits.Number>) -> Array<Digits.Number>:
  match bins:
    case Nil{}: histogram
    case Con{Bin{holes, even, odd}, rest}:
      emit_with(~add,rest,deposit_pair(~add,holes,even,odd,histogram))
