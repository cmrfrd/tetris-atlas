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

def add_bin(+base: Nat, +holes: Nat, left: Bin, right: Bin) -> Bin:
  Bin{_, even, odd} = left
  Bin{_, more_even, more_odd} = right
  Bin{holes, Digits.add_at(base, even, more_even), Digits.add_at(base, odd, more_odd)}

def merge_head(order: Cmp, +base: Nat, +holes: Nat, left: Bin, right: Bin,
  take_left: Unit -> +List<Bin>, take_both: Unit -> +List<Bin>, take_right: Unit -> +List<Bin>) -> +List<Bin>:
  match order:
    case LT{}: Con{left, take_left(Unit{})}
    case EQ{}: Con{add_bin(base, holes, left, right), take_both(Unit{})}
    case GT{}: Con{right, take_right(Unit{})}

def merge_at(+left: +List<Bin>, +right: +List<Bin>, +base: Nat) -> +List<Bin>:
  match left right:
    case Nil{} _: right
    case _ Nil{}: left
    case Con{Bin{+h, +a, +b}, +rest} Con{Bin{+k, +c, +d}, +tail}:
      merge_head(Nat.cmp(h, k), base, h, Bin{h,a,b}, Bin{k,c,d},
        unit => merge_at(rest, right, base), unit => merge_at(rest, tail, base), unit => merge_at(left, tail, base))

def add(left: +List<Bin>, right: +List<Bin>) -> +List<Bin>:
  merge_at(left, right, Digits.radix())

def emit(bins: +List<Bin>, histogram: Array<Digits.Number>) -> Array<Digits.Number>:
  match bins:
    case Nil{}: histogram
    case Con{Bin{holes, even, odd}, rest}:
      +index = U32.from_nat(Nat.mul(holes, 2n))
      updated = Sweep.add_mass(~Digits.Number, ~Digits.add, index, even, histogram)
      emit(rest, Sweep.add_mass(~Digits.Number, ~Digits.add, U32.add(index, 1), odd, updated))
