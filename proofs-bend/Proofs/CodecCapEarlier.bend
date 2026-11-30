import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ./CodecCapDifference.bend as Difference
import ./CodecCapEarlierLaws.bend as Laws
import ./CodecCapUnion.bend as UnionProofs
import ./CodecCapUnionLaws.bend as Union
import ./CodecExclusionWalk.bend as Walk

def ref_count(+n: Nat, cursor: Filter.BucketCursor) -> Nat:
  Codec.count(n, Union.reference(n, cursor))

def next_width(+p: Nat, +k: Nat, width: {Nat.add(p, 1n+k) == 200n : Nat}) ->
  {Nat.add(1n+p, k) == 200n : Nat}:
  Walk.next_width(p, k, 200n, width)

def Exact(+n: Nat, +cursor: Filter.BucketCursor) -> Data:
  {Filter.family_mass(cursor) == ref_count(n, cursor) : Nat}

def child_exact(+p: Nat, +k: Nat, +prefix: Word(p), +bit: Bool,
  width: {Nat.add(1n+p, k) == 200n : Nat}) -> Exact(k, Filter.family_step(Laws.at(p, prefix), bit)):
  %Difference.scan_appended(p, Filter.family_start(), prefix, bit) : Exact(k, _)
  Union.codec_cap_union_prefix_mass_exact(1n+p, k, UnionProofs.push(p, prefix, bit), width)


def advance(+p: Nat, +prefix: Word(p), +bit: Bool) ->
  {Laws.at(1n+p, UnionProofs.push(p, prefix, bit)) == Filter.family_step(Laws.at(p, prefix), bit) : Filter.BucketCursor}:
  Difference.scan_appended(p, Filter.family_start(), prefix, bit)

def Laws.codec_two_cap_native_earlier_exact(n, p, prefix, word, width):
  Walk.rooted(~Filter.BucketCursor, ~Laws.at, ~UnionProofs.push, ~(s => b => Filter.family_step(s, b)),
    ~Union.accepts_family, ~Filter.family_mass, ~200n, ~advance,
    ~(n => p => w => fits => Union.codec_cap_union_prefix_mass_exact(p, n, w, fits)),
    n, p, prefix, word, width)
