import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Native
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigitsLaws.bend as Values
import ./CodecResidualResidueLaws.bend as Cursor
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecWideRankLaws.bend as Rank
import ./CodecWordPopulationLaws.bend as Words

# 405. Native rank and select within scalar catalog suffixes

def table(+n: Nat, key: Catalog.Key, prefix: +List<Bool>) -> Codec.Table<n>:
  Codec.build(~Catalog.Key, ~Catalog.structural, n, key, Words.seen(Route.grow(prefix, Words.Root{})))

def cursor(+key: Catalog.Key, prefix: +List<Bool>) -> Sweep.Cursor:
  Sweep.Cursor{Residual.rules(key), Cursor.reached(key, prefix)}

# Guarantees: the production rank walk on a fitting scalar suffix returns exactly the catalog suffix rank.
# Why it matters: a native rank from the reached cursor has the same accepted words and ordering as the reference.
law codec_row_sweep_public_scalar_suffix_rank:
  for +quota: Nat
  for +n: Nat
  for +key: Catalog.Key
  for +prefix: +List<Bool>
  for +word: Word(n)
  for valid: {Catalog.valid(key) == True{} : Bool}
  for fits: {Nat.add(List.length(&2, Bool, prefix), n) == Catalog.width(key) : Nat}
  for small: {Nat.is_le(n, 47n) == True{} : Bool}
  for +radix: {1n+quota == Digits.radix_at(Digits.upper_quota(), Digits.lower_quota()) : Nat}
  {Rank.value(1n+quota, Native.rank_using(~Native.mass_at, 1n+quota, n, cursor(key, prefix), word)) ==
    Codec.rank(n, table(n, key, prefix), word) : Maybe<&2, Nat>}

# Guarantees: for a canonical index, the production select walk on a fitting scalar suffix agrees with catalog selection.
# Why it matters: both rejected indices and accepted suffix words use the checked catalog branch intervals.
law codec_row_sweep_public_scalar_suffix_select:
  for +quota: Nat
  for +n: Nat
  for +key: Catalog.Key
  for +prefix: +List<Bool>
  for +id: Digits.Number
  for valid: {Catalog.valid(key) == True{} : Bool}
  for fits: {Nat.add(List.length(&2, Bool, prefix), n) == Catalog.width(key) : Nat}
  for small: {Nat.is_le(n, 47n) == True{} : Bool}
  for +radix: {1n+quota == Digits.radix_at(Digits.upper_quota(), Digits.lower_quota()) : Nat}
  for canonical: Sub.Valid(1n+quota, 11n, id)
  {Native.select_using(~Native.mass_at, 1n+quota, n, cursor(key, prefix), id) ==
    Codec.select(n, table(n, key, prefix), Values.value(1n+quota, id)) : Maybe<&2, Word(n)>}

# Guarantees: every ID returned by native rank decodes to the original word within a fitting scalar suffix.
# Why it matters: the encoder's actual output satisfies the decoder's canonical digit bound.
law codec_row_sweep_public_scalar_suffix_round_trip_word:
  for +quota: Nat
  for +n: Nat
  for +key: Catalog.Key
  for +prefix: +List<Bool>
  for +word: Word(n)
  for +id: Digits.Number
  for valid: {Catalog.valid(key) == True{} : Bool}
  for fits: {Nat.add(List.length(&2, Bool, prefix), n) == Catalog.width(key) : Nat}
  for small: {Nat.is_le(n, 47n) == True{} : Bool}
  for +radix: {1n+quota == Digits.radix_at(Digits.upper_quota(), Digits.lower_quota()) : Nat}
  for positive: {Nat.is_le(1n, quota) == True{} : Bool}
  for ranked: {Native.rank_using(~Native.mass_at, 1n+quota, n, cursor(key, prefix), word) == Some{id} : Maybe<&2, Digits.Number>}
  {Native.select_using(~Native.mass_at, 1n+quota, n, cursor(key, prefix), id) == Some{word} : Maybe<&2, Word(n)>}

# Guarantees: every word returned by native select ranks back to the same canonical ID within a fitting scalar suffix.
# Why it matters: the round trip preserves the actual digit sequence as well as the numeric value.
law codec_row_sweep_public_scalar_suffix_round_trip_id:
  for +quota: Nat
  for +n: Nat
  for +key: Catalog.Key
  for +prefix: +List<Bool>
  for +word: Word(n)
  for +id: Digits.Number
  for valid: {Catalog.valid(key) == True{} : Bool}
  for fits: {Nat.add(List.length(&2, Bool, prefix), n) == Catalog.width(key) : Nat}
  for small: {Nat.is_le(n, 47n) == True{} : Bool}
  for +radix: {1n+quota == Digits.radix_at(Digits.upper_quota(), Digits.lower_quota()) : Nat}
  for positive: {Nat.is_le(1n, quota) == True{} : Bool}
  for id_ok: Sub.Valid(1n+quota, 11n, id)
  for selected: {Native.select_using(~Native.mass_at, 1n+quota, n, cursor(key, prefix), id) == Some{word} : Maybe<&2, Word(n)>}
  {Native.rank_using(~Native.mass_at, 1n+quota, n, cursor(key, prefix), word) == Some{id} : Maybe<&2, Digits.Number>}
