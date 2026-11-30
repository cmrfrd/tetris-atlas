import Base
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecDigits.bend as Digits
import ./Arithmetic.bend as A
import ./CodecDigitsLaws.bend as Values
import ./CodecDigitSubtract.bend as Sub

def ScalarCorrection(+base: Nat, +fuel: Nat, +id: Digits.Number, +count: Nat) -> Type:
  {Values.value(base, Filter.subtract_count_at(base, id, count)) == Nat.sub(Values.value(base, id), count) : Nat}
    & Sub.Valid(base, fuel, Filter.subtract_count_at(base, id, count))

def scalar_correction(+quota: Nat, +fuel: Nat, +id: Digits.Number, +count: Nat,
  +valid: Sub.Valid(1n+quota, 2n+fuel, id),
  +small: {Nat.is_le(1n+count, Nat.mul(1n+quota, 1n+quota)) == True{} : Bool},
  +covered: {Nat.is_le(count, Values.value(1n+quota, id)) == True{} : Bool}) ->
  ScalarCorrection(1n+quota, 2n+fuel, id, count):
  match count:
    case 0n:
      +n = Values.value(1n+quota, id)
      (Equal.sym(Nat, Nat.sub(n, 0n), n, A.sub_zero(n)), valid)
    case 1n+k:
      +base = {1n+quota : Nat}
      +right = Digits.from_nat_at(base, 1n+k)
      +out = Filter.subtract_count_at(base, id, 1n+k)
      +n = Values.value(base, id)
      +lifted = Values.value(base, right)
      +used = Nat.add(lifted, 0n)
      +same = Equal.trans(Nat, used, lifted, 1n+k, A.add_zero(lifted), Values.codec_digits_lift_exact(quota, 1n+k))
      %same : {Values.value(base, out) == Nat.sub(n, _) : Nat} & Sub.Valid(base, 2n+fuel, out)
      Sub.finish_subtraction(base, 2n+fuel, out, used, n,
        Sub.restore(2n+fuel, quota, id, right, 0n, valid, Sub.scalar_valid(quota, fuel, 1n+k, small), {==},
          A.le_left(1n+k, used, n, Equal.sym(Nat, used, 1n+k, same), covered)))
