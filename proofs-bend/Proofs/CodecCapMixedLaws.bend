import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCounting.bend as Count
import ./CodecCapUnionLaws.bend as Original

# 79. Exact union of the original and split-hole exclusions

def accepts(cursor: Filter.MixedCursor) -> Bool:
  Filter.Mixed{original, split} = cursor
  Bool.or(Original.accepts_family(original), Original.accepts_family(split))

def step(n: Nat, cursor: Filter.MixedCursor, bit: Bool) -> Filter.MixedCursor:
  Filter.mixed_step(cursor, bit)

def tree(+n: Nat, cursor: Filter.MixedCursor) -> Codec.Table<n>:
  Count.expand(~Filter.MixedCursor, ~step, ~accepts, n, cursor)

def read(+p: Nat, +cursor: Filter.MixedCursor, word: Word(p)) -> Filter.MixedCursor:
  match p word:
    case 0n WNil{}: cursor
    case 1n+k WCon{bit, tail}: read(k, Filter.mixed_step(cursor, bit), tail)

def at(+p: Nat, word: Word(p)) -> Filter.MixedCursor:
  read(p, Filter.mixed_start(), word)

# Guarantees: summing the six native bucket counts gives the exact number of distinct accepted continuations at every prefix.
# Why it matters: the mixed-family codec can use a single exclusion count in its offset and selection walks.
law codec_cap_mixed_prefix_count_exact:
  for +n: Nat
  for +p: Nat
  for +prefix: Word(p)
  for +width: {Nat.add(p, n) == 200n : Nat}
  {Filter.mixed_mass(at(p, prefix)) == Codec.count(n, tree(n, at(p, prefix))) : Nat}
