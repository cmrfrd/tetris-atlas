import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ./CodecCapUnionLaws.bend as Union

# 65. Native exclusion offsets for the two-cap codec

def offset(left: Nat, suffix: Filter.Earlier) -> Filter.Earlier:
  match suffix:
    case Filter.Excluded{}: Filter.Excluded{}
    case Filter.Before{lower}: Filter.Before{Nat.add(left, lower)}

# A zero branch comes before a one branch. The leaf determines exclusion.
def reference(+n: Nat, table: Codec.Table<n>, word: Word(n)) -> Filter.Earlier:
  match n table word:
    case 0n Codec.Table{_, False{}} WNil{}: Filter.Before{0n}
    case 0n Codec.Table{_, True{}} WNil{}: Filter.Excluded{}
    case 1n+k Codec.Table{_, Codec.Fork{zero, one}} WCon{False{}, tail}: reference(k, zero, tail)
    case 1n+k Codec.Table{_, Codec.Fork{zero, one}} WCon{True{}, tail}:
      offset(Codec.count(k, zero), reference(k, one, tail))

def at(+p: Nat, prefix: Word(p)) -> Filter.BucketCursor:
  Union.read_family(p, Filter.family_start(), prefix)

def native(+n: Nat, cursor: Filter.BucketCursor, removed: Nat, word: Word(n)) -> Filter.Earlier:
  Filter.earlier_with(~Filter.BucketCursor, ~cursor => bit => Filter.family_step(cursor, bit),
    ~Filter.family_mass, n, cursor, removed, word)

# Guarantees: at every valid prefix, the production exclusion walk rejects exactly the reference family and otherwise returns its exact offset within that prefix.
# Why it matters: the encoder can derive the offset without storing the decision tree or recounting the one branch.
law codec_two_cap_native_earlier_exact:
  for +n: Nat
  for +p: Nat
  for +prefix: Word(p)
  for +word: Word(n)
  for +width: {Nat.add(p, n) == 200n : Nat}
  {native(n, at(p, prefix), Filter.family_mass(at(p, prefix)), word) ==
    reference(n, Union.reference(n, at(p, prefix)), word) : Filter.Earlier}
