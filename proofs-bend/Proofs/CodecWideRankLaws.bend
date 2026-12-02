import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Wide
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigitsLaws.bend as Values
import ./CodecWideSelectLaws.bend as Select

# 87. Native structural rank value

def value(+base: Nat, rank: Maybe<&2, Digits.Number>) -> Maybe<&2, Nat>:
  match rank:
    case None{}: None{}
    case Some{id}: Some{Values.value(base, id)}

# Guarantees: the native structural encoder accepts the same words and returns the same numeric rank as the reference when the sweep has exact weights and matching leaves.
# Why it matters: the encoder and decoder can start from one checked structural count and leaf invariant.
law codec_wide_native_rank_using_exact:
  for ~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +fuel: Nat
  for +n: Nat
  for +cursor: Sweep.Cursor
  for +table: Codec.Table<n>
  for +word: Word(n)
  for ready: Select.Ready_using(~weight, 1n+quota, fuel, n, cursor, table)
  {value(1n+quota, Wide.rank_using(~weight, 1n+quota, n, cursor, word)) == Codec.rank(n, table, word) : Maybe<&2, Nat>}

# Guarantees: the legacy counter interface gives the same checked rank when weights and leaves agree.
# Why it matters: the encoder and decoder can start from one checked structural count and leaf invariant.
law codec_wide_native_rank_value_exact:
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +fuel: Nat
  for +n: Nat
  for +cursor: Sweep.Cursor
  for +table: Codec.Table<n>
  for +word: Word(n)
  for ready: Select.Ready(~weight, 1n+quota, fuel, n, cursor, table)
  {value(1n+quota, Wide.rank_at(~weight, 1n+quota, n, cursor, word)) == Codec.rank(n, table, word) : Maybe<&2, Nat>}

def ValidRank(+base: Nat, +fuel: Nat, rank: Maybe<&2, Digits.Number>) -> Data:
  match rank:
    case None{}: Unit
    case Some{id}: Sub.Valid(base, fuel, id)

# Guarantees: native structural ranking preserves digit validity, allowing at most one extra digit per traversed bit.
# Why it matters: the returned rank has valid limbs for native scalar correction. A sharper size bound can recover the public index limit.
law codec_wide_native_rank_using_canonical:
  for ~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +fuel: Nat
  for +n: Nat
  for +cursor: Sweep.Cursor
  for +table: Codec.Table<n>
  for +word: Word(n)
  for +positive: {Nat.is_le(1n, quota) == True{} : Bool}
  for ready: Select.Ready_using(~weight, 1n+quota, fuel, n, cursor, table)
  ValidRank(1n+quota, Nat.add(n, fuel), Wide.rank_using(~weight, 1n+quota, n, cursor, word))

# Guarantees: native structural ranking preserves digit validity, allowing at most one extra digit per traversed bit.
# Why it matters: the returned rank has valid limbs for native scalar correction. A sharper size bound can recover the public index limit.
law codec_wide_native_rank_canonical:
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +fuel: Nat
  for +n: Nat
  for +cursor: Sweep.Cursor
  for +table: Codec.Table<n>
  for +word: Word(n)
  for +positive: {Nat.is_le(1n, quota) == True{} : Bool}
  for ready: Select.Ready(~weight, 1n+quota, fuel, n, cursor, table)
  ValidRank(1n+quota, Nat.add(n, fuel), Wide.rank_at(~weight, 1n+quota, n, cursor, word))
