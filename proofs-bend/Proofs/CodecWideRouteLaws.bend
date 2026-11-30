import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweepWide.bend as Wide
import ./CodecDigitsLaws.bend as Values
import ./CodecDigitSubtract.bend as Sub

# 68. Native selection branch

# Guarantees: native branch selection agrees with the natural interval split when both input indices are canonical and the child queries agree.
# Why it matters: the filled branch receives an exact canonical index after the left interval is subtracted.
law codec_wide_select_branch_exact:
  for +n: Nat
  for +quota: Nat
  for +fuel: Nat
  for +id: Digits.Number
  for +left: Digits.Number
  for +id_ok: Sub.Valid(1n+quota, fuel, id)
  for +left_ok: Sub.Valid(1n+quota, fuel, left)
  for -zero: Digits.Number -> Maybe<&2, Word(n)>
  for -one: Digits.Number -> Maybe<&2, Word(n)>
  for -zero_scalar: Nat -> Maybe<&2, Word(n)>
  for -one_scalar: Nat -> Maybe<&2, Word(n)>
  for zero_exact: @+index: Digits.Number -> Sub.Valid(1n+quota, fuel, index) ->
    {zero(index) == zero_scalar(Values.value(1n+quota, index)) : Maybe<&2, Word(n)>}
  for one_exact: @+index: Digits.Number -> Sub.Valid(1n+quota, fuel, index) ->
    {one(index) == one_scalar(Values.value(1n+quota, index)) : Maybe<&2, Word(n)>}
  {Wide.choose_at(n, 1n+quota, id, left, zero, one) == Codec.select_branch(n,
    Codec.route(Values.value(1n+quota, left), Values.value(1n+quota, id)), zero_scalar, one_scalar) : Maybe<&2, Word(1n+n)>}
