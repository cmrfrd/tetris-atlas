import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ./CodecCapDifferenceLaws.bend as Difference
import ./CodecCapEarlierLaws.bend as Earlier

# 66. Rank correction for the two-cap codec

def correct(base: Maybe<&2, Nat>, earlier: Filter.Earlier) -> Maybe<&2, Nat>:
  match base earlier:
    case Some{id} Filter.Before{skipped}: Some{Nat.sub(id, skipped)}
    case _ _: None{}

def corrected(+n: Nat, +p: Nat, +extra: Nat, +prefix: Word(p), +word: Word(n)) -> Maybe<&2, Nat>:
  +state = Difference.at_prefix(p, extra, prefix)
  +cursor = Earlier.at(p, prefix)
  correct(Codec.rank(n, Difference.base_table(n, state), word),
    Earlier.native(n, cursor, Filter.family_mass(cursor), word))

# Guarantees: correcting the exact structural rank with the production exclusion walk gives the dense retained reference rank at every valid prefix.
# Why it matters: the native encoder can use one structural rank and one exclusion offset. The optimized base rank and digit subtraction must implement the natural-number reference operations.
law codec_two_cap_rank_correction_exact:
  for +n: Nat
  for +p: Nat
  for +extra_holes: Nat
  for +prefix: Word(p)
  for +word: Word(n)
  for +width: {Nat.add(p, n) == 200n : Nat}
  {corrected(n, p, extra_holes, prefix, word) ==
    Codec.rank(n, Difference.keep_table(n, Difference.at_prefix(p, extra_holes, prefix)), word) : Maybe<&2, Nat>}
