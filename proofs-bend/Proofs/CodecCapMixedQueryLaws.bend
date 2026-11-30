import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ./CodecCapMixedLaws.bend as Mixed
import ./CodecCapMixedDifferenceLaws.bend as Difference
import ./CodecExclusionReference.bend as Walk

# 84. Native rank correction for the mixed codec

def earlier(+n: Nat, +cursor: Filter.MixedCursor, word: Word(n)) -> Filter.Earlier:
  Filter.earlier_with(~Filter.MixedCursor, ~(s => b => Filter.mixed_step(s, b)),
    ~Filter.mixed_mass, n, cursor, Filter.mixed_mass(cursor), word)

# Guarantees: the mixed native walk agrees with the excluded reference language at every valid prefix.
# Why it matters: it rejects precisely the excluded words and gives every retained word its exact skipped count.
law codec_cap_mixed_earlier_exact:
  for +n: Nat
  for +p: Nat
  for +prefix: Word(p)
  for +word: Word(n)
  for width: {Nat.add(p, n) == 200n : Nat}
  {earlier(n, Mixed.at(p, prefix), word) == Walk.reference(n, Mixed.tree(n, Mixed.at(p, prefix)), word) : Filter.Earlier}

# Guarantees: applying the native mixed skip to the exact structural rank gives exactly the retained rank.
# Why it matters: once the native structural rank agrees with its reference, only the digit representation of the subtraction remains.
law codec_cap_mixed_native_rank_correction_exact:
  for +n: Nat
  for +p: Nat
  for +extra: Nat
  for +prefix: Word(p)
  for +word: Word(n)
  for +width: {Nat.add(p, n) == 200n : Nat}
  {Walk.correct(Codec.rank(n, Difference.base_table(n, Difference.at(p, extra, prefix)), word),
      earlier(n, Mixed.at(p, prefix), word)) ==
    Codec.rank(n, Difference.kept_table(n, Difference.at(p, extra, prefix)), word) : Maybe<&2, Nat>}
