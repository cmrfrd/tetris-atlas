import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecCapDifferenceLaws.bend as Difference
import ./CodecDigitsLaws.bend as Values
import ./CodecDigitSubtract.bend as Sub
import ./CodecWideSelectLaws.bend as Wide

# 70. Native filtered selection walk

def pattern(state: Difference.State) -> Filter.BucketCursor:
  Difference.State{_, _, scan} = state
  scan

def native(~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +n: Nat, cursor: Sweep.Cursor,
  state: Difference.State, removed: Nat, id: Digits.Number) -> Maybe<&2, Word(n)>:
  Filter.select_with_using(~Filter.BucketCursor, ~scan => bit => Filter.family_step(scan, bit), ~Filter.family_mass,
    ~weight, base, n, cursor, pattern(state), removed, id)

def FitsScalar(+base: Nat, +count: Nat) -> Data:
  {Nat.is_le(1n+count, Nat.mul(base, base)) == True{} : Bool}

# Guarantees: the native two-cap decoder walk gives the dense retained reference result whenever the base counts and leaves agree, the index is canonical, and the initial excluded count fits in two digits.
# Why it matters: the filtered decoder can take the zero-exclusion shortcut and derive right-hand exclusion counts without changing the selected board or the rejection condition.
law codec_two_cap_native_select_exact:
  for ~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +fuel: Nat
  for +n: Nat
  for +p: Nat
  for +extra_holes: Nat
  for +prefix: Word(p)
  for +width: {Nat.add(p, n) == 200n : Nat}
  for +cursor: Sweep.Cursor
  for +id: Digits.Number
  for +ready: Wide.Ready_using(~weight, 1n+quota, 2n+fuel, n, cursor, Difference.base_table(n, Difference.at_prefix(p, extra_holes, prefix)))
  for id_ok: Sub.Valid(1n+quota, 2n+fuel, id)
  for small: FitsScalar(1n+quota, Difference.removed_mass(Difference.at_prefix(p, extra_holes, prefix)))
  {native(~weight, 1n+quota, n, cursor, Difference.at_prefix(p, extra_holes, prefix),
      Difference.removed_mass(Difference.at_prefix(p, extra_holes, prefix)), id) ==
    Codec.select(n, Difference.keep_table(n, Difference.at_prefix(p, extra_holes, prefix)), Values.value(1n+quota, id)) : Maybe<&2, Word(n)>}
