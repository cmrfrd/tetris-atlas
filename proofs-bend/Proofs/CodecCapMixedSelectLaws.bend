import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecCapMixedDifferenceLaws.bend as Diff
import ./CodecCapMixedLaws.bend as Mixed
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigitsLaws.bend as Values
import ./CodecExclusionSelectLaws.bend as Select
import ./CodecWideSelectLaws.bend as Wide

# 86. Mixed native selection walkthrough

def pattern(state: Diff.State) -> Filter.MixedCursor:
  Diff.State{_, _, scan} = state
  scan

def native(~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +n: Nat, cursor: Sweep.Cursor,
  +pattern: Filter.MixedCursor, id: Digits.Number) -> Maybe<&2, Word(n)>:
  Filter.select_with_using(~Filter.MixedCursor, ~(s => b => Filter.mixed_step(s, b)), ~Filter.mixed_mass,
    ~weight, base, n, cursor, pattern, Filter.mixed_mass(pattern), id)

# Guarantees: with exact canonical structural counts and a canonical index, the native mixed decoder walk gives the retained reference selection.
# Why it matters: exactness of the six-bucket filter and its count bound suffice to route every in-range or out-of-range index once the base sweep is verified.
law codec_cap_mixed_native_select_exact:
  for ~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +fuel: Nat
  for +n: Nat
  for +p: Nat
  for +extra: Nat
  for +prefix: Word(p)
  for +width: {Nat.add(p, n) == 200n : Nat}
  for +cursor: Sweep.Cursor
  for +id: Digits.Number
  for base_ready: Wide.Ready_using(~weight, 1n+quota, 2n+fuel, n, cursor, Diff.base_table(n, Diff.at(p, extra, prefix)))
  for id_ok: Sub.Valid(1n+quota, 2n+fuel, id)
  for small: Select.FitsScalar(1n+quota, Filter.mixed_mass(Mixed.at(p, prefix)))
  {native(~weight, 1n+quota, n, cursor, Mixed.at(p, prefix), id) ==
    Codec.select(n, Diff.kept_table(n, Diff.at(p, extra, prefix)), Values.value(1n+quota, id)) : Maybe<&2, Word(n)>}
