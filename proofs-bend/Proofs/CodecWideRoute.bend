import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweepWide.bend as Wide
import ./Arithmetic.bend as A
import ./CodecDigits.bend as DigitProofs
import ./CodecDigitsLaws.bend as Values
import ./CodecDigitSubtract.bend as Sub
import ./CodecWideRouteLaws.bend as Laws

def attach(+n: Nat, +bit: Bool, -native: Maybe<&2, Word(n)>, -scalar: Maybe<&2, Word(n)>,
  exact: {native == scalar : Maybe<&2, Word(n)>}) ->
  {Codec.prepend(n, bit, native) == Codec.prepend(n, bit, scalar) : Maybe<&2, Word(1n+n)>}:
  Equal.cong(Maybe<&2, Word(n)>, Maybe<&2, Word(1n+n)>, word => Codec.prepend(n, bit, word), native, scalar, exact)

def RightIndex(+base: Nat, +fuel: Nat, +id: Digits.Number, +left: Digits.Number, +out: Digits.Number) -> Type:
  {Values.value(base, out) == Nat.sub(Values.value(base, id), Values.value(base, left)) : Nat}
    & Sub.Valid(base, fuel, out)

def shifted_index(+quota: Nat, +fuel: Nat, +id: Digits.Number, +left: Digits.Number,
  +id_ok: Sub.Valid(1n+quota, fuel, id), +left_ok: Sub.Valid(1n+quota, fuel, left),
  beyond: {Nat.is_lt(Values.value(1n+quota, id), Values.value(1n+quota, left)) == False{} : Bool}) ->
  RightIndex(1n+quota, fuel, id, left, Digits.subtract_at(1n+quota, id, left, 0n)):
  +base = {1n+quota : Nat}
  +index = Values.value(base, id)
  +lo = Values.value(base, left)
  +used = Nat.add(lo, 0n)
  +param = Digits.subtract_at(base, id, left, 0n)
  %A.add_zero(lo) : {Values.value(base, param) == Nat.sub(index, _) : Nat} & Sub.Valid(base, fuel, param)
  Sub.finish_subtraction(base, fuel, param, used, index,
    Sub.restore(fuel, quota, id, left, 0n, id_ok, left_ok, {==},
      A.le_left(lo, used, index, Equal.sym(Nat, used, lo, A.add_zero(lo)), Sub.fits_low(index, lo, beyond))))

def attach_right(+n: Nat, +base: Nat, +fuel: Nat, +id: Digits.Number, +left: Digits.Number,
  -one: Digits.Number -> Maybe<&2, Word(n)>, -scalar: Nat -> Maybe<&2, Word(n)>,
  exact: @+index: Digits.Number -> Sub.Valid(base, fuel, index) ->
    {one(index) == scalar(Values.value(base, index)) : Maybe<&2, Word(n)>},
  shift: RightIndex(base, fuel, id, left, Digits.subtract_at(base, id, left, 0n))) ->
  {Codec.prepend(n, True{}, one(Digits.subtract_at(base, id, left, 0n))) ==
    Codec.prepend(n, True{}, scalar(Nat.sub(Values.value(base, id), Values.value(base, left)))) : Maybe<&2, Word(1n+n)>}:
  (value, valid) = shift
  +out = Digits.subtract_at(base, id, left, 0n)
  %value : {Codec.prepend(n, True{}, one(out)) == Codec.prepend(n, True{}, scalar(_)) : Maybe<&2, Word(1n+n)>}
  attach(n, True{}, one(out), scalar(Values.value(base, out)), exact(out, valid))

def branch(+inside: Bool, +n: Nat, +quota: Nat, +fuel: Nat, +id: Digits.Number, +left: Digits.Number,
  +id_ok: Sub.Valid(1n+quota, fuel, id), +left_ok: Sub.Valid(1n+quota, fuel, left),
  same: {Nat.is_lt(Values.value(1n+quota, id), Values.value(1n+quota, left)) == inside : Bool},
  -zero: Digits.Number -> Maybe<&2, Word(n)>, -one: Digits.Number -> Maybe<&2, Word(n)>,
  -zero_scalar: Nat -> Maybe<&2, Word(n)>, -one_scalar: Nat -> Maybe<&2, Word(n)>,
  zero_exact: @+index: Digits.Number -> Sub.Valid(1n+quota, fuel, index) ->
    {zero(index) == zero_scalar(Values.value(1n+quota, index)) : Maybe<&2, Word(n)>},
  one_exact: @+index: Digits.Number -> Sub.Valid(1n+quota, fuel, index) ->
    {one(index) == one_scalar(Values.value(1n+quota, index)) : Maybe<&2, Word(n)>}) ->
  {Wide.branch_at(n, 1n+quota, inside, id, left, zero, one) == Codec.select_branch(n,
    Codec.route_if(inside, Values.value(1n+quota, left), Values.value(1n+quota, id)), zero_scalar, one_scalar) : Maybe<&2, Word(1n+n)>}:
  match inside:
    case True{}: attach(n, False{}, zero(id), zero_scalar(Values.value(1n+quota, id)), zero_exact(id, id_ok))
    case False{}:
      attach_right(n, 1n+quota, fuel, id, left, one, one_scalar, one_exact,
        shifted_index(quota, fuel, id, left, id_ok, left_ok, same))

def Laws.codec_wide_select_branch_exact(n, quota, fuel, id, left, id_ok, left_ok, zero, one,
  zero_scalar, one_scalar, zero_exact, one_exact):
  +base = {1n+quota : Nat}
  +i = Values.value(base, id)
  +l = Values.value(base, left)
  +compare = Equal.cong(Cmp, Bool, result => Cmp.is_lt(result), Digits.cmp(id, left), Nat.cmp(i, l),
    Values.codec_digits_compare_exact(quota, fuel, id, left, id_ok, left_ok))
  +inside = Nat.is_lt(i, l)
  %Equal.sym(Bool, Digits.lt(id, left), inside, compare) :
    {Wide.branch_at(n, base, _, id, left, zero, one) == Codec.select_branch(n, Codec.route(l, i), zero_scalar, one_scalar) : Maybe<&2, Word(1n+n)>}
  branch(inside, n, quota, fuel, id, left, id_ok, left_ok, {==}, zero, one, zero_scalar, one_scalar, zero_exact, one_exact)
