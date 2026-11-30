import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCapPrefix.bend as Prefix
import ./CodecExclusionReference.bend as Walk

# 57. Exact combined two-cap prefix masses

def read_family(+p: Nat, +cursor: Filter.BucketCursor, word: Word(p)) -> Filter.BucketCursor:
  match p word:
    case 0n WNil{}: cursor
    case 1n+k WCon{bit, tail}: read_family(k, Filter.family_step(cursor, bit), tail)

def at(+p: Nat, word: Word(p)) -> Filter.BucketCursor:
  read_family(p, Filter.family_start(), word)

def accepts_family(cursor: Filter.BucketCursor) -> Bool:
  Filter.Buckets{a, b, c} = cursor
  Bool.or(Prefix.accept(a), Bool.or(Prefix.accept(b), Prefix.accept(c)))

def reference(+n: Nat, cursor: Filter.BucketCursor) -> Codec.Table<n>:
  Walk.tree(~Filter.BucketCursor, ~(s => b => Filter.family_step(s, b)), ~accepts_family, n, cursor)

# Guarantees: the actual three-bucket cursor sums each distinct accepted continuation exactly once at every 200-bit prefix.
# Why it matters: the filtered rank and select can use a single exclusion count for each branch.
law codec_cap_union_prefix_mass_exact:
  for +p: Nat
  for +n: Nat
  for +word: Word(p)
  for +width: {Nat.add(p, n) == 200n : Nat}
  {Filter.family_mass(read_family(p, Filter.family_start(), word)) ==
    Codec.count(n, reference(n, read_family(p, Filter.family_start(), word))) : Nat}
