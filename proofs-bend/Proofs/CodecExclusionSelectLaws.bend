import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigitsLaws.bend as Values
import ./CodecExclusionReference.bend as Walk
import ./CodecWideSelectLaws.bend as Wide

# 85. Selection with a counted exclusion automaton

def kept(~D: Data, ~step: D -> Bool -> D, ~drop: D -> Bool, +n: Nat, table: Codec.Table<n>, +pattern: D) -> Codec.Table<n>:
  match n table:
    case 0n Codec.Table{_, accept}: Codec.leaf(Bool.and(accept, Bool.not(drop(pattern))))
    case 1n+k Codec.Table{_, Codec.Fork{zero, one}}:
      Codec.fork(k, kept(~D, ~step, ~drop, k, zero, step(pattern, False{})),
        kept(~D, ~step, ~drop, k, one, step(pattern, True{})))

def Mass(~D: Data, ~step: D -> Bool -> D, ~drop: D -> Bool, ~mass: D -> Nat,
  +n: Nat, +table: Codec.Table<n>, +pattern: D) -> Data:
  Sigma<&2, &2, {mass(pattern) == Walk.count(~D, ~step, ~drop, n, pattern) : Nat}, _ =>
    {Codec.count(n, table) == Nat.add(Walk.count(~D, ~step, ~drop, n, pattern),
      Codec.count(n, kept(~D, ~step, ~drop, n, table, pattern))) : Nat}>

def Ready(~D: Data, ~step: D -> Bool -> D, ~drop: D -> Bool, ~mass: D -> Nat,
  +n: Nat, +table: Codec.Table<n>, +pattern: D) -> Data:
  match n table:
    case 0n Codec.Table{_, _}: Mass(~D, ~step, ~drop, ~mass, 0n, table, pattern)
    case 1n+k Codec.Table{_, Codec.Fork{zero, one}}:
      Sigma<&2, &2, Mass(~D, ~step, ~drop, ~mass, 1n+k, table, pattern), _ =>
        Sigma<&2, &2, Ready(~D, ~step, ~drop, ~mass, k, zero, step(pattern, False{})), _ =>
          Ready(~D, ~step, ~drop, ~mass, k, one, step(pattern, True{}))>>

def FitsScalar(+base: Nat, +count: Nat) -> Data:
  {Nat.is_le(1n+count, Nat.mul(base, base)) == True{} : Bool}

# Guarantees: the actual filtered decoder walk selects the retained reference word given exact canonical structural weights, an exact partition, and a bounded exclusion count.
# Why it matters: the same proof handles any counted exclusion and verifies the zero-exclusion shortcut and right-branch count subtraction.
law codec_native_exclusion_select_exact:
  for ~D: Data
  for ~step: D -> Bool -> D
  for ~drop: D -> Bool
  for ~mass: D -> Nat
  for ~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +fuel: Nat
  for +n: Nat
  for +cursor: Sweep.Cursor
  for +table: Codec.Table<n>
  for +pattern: D
  for +removed: Nat
  for +id: Digits.Number
  for base_ready: Wide.Ready_using(~weight, 1n+quota, 2n+fuel, n, cursor, table)
  for +drop_ready: Ready(~D, ~step, ~drop, ~mass, n, table, pattern)
  for id_ok: Sub.Valid(1n+quota, 2n+fuel, id)
  for exact: {mass(pattern) == removed : Nat}
  for small: FitsScalar(1n+quota, removed)
  {Filter.select_with_using(~D, ~step, ~mass, ~weight, 1n+quota, n, cursor, pattern, removed, id) ==
    Codec.select(n, kept(~D, ~step, ~drop, n, table, pattern), Values.value(1n+quota, id)) : Maybe<&2, Word(n)>}
