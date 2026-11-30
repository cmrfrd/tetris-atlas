import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ./CodecCapMixed.bend as Proofs
import ./CodecCapMixedLaws.bend as Mixed
import ./CodecCapMixedDifference.bend as DiffProofs
import ./CodecCapMixedDifferenceLaws.bend as Diff
import ./CodecCapMixedQueryLaws.bend as Laws
import ./CodecCapUnion.bend as Union
import ./CodecExclusionWalk.bend as WalkProofs
import ./CodecExclusionReference.bend as Walk

def advance(+p: Nat, +prefix: Word(p), +bit: Bool) ->
  {Mixed.at(1n+p, Union.push(p, prefix, bit)) == Filter.mixed_step(Mixed.at(p, prefix), bit) : Filter.MixedCursor}:
  Proofs.read_push(p, Filter.mixed_start(), prefix, bit)

def Laws.codec_cap_mixed_earlier_exact(n, p, prefix, word, width):
  WalkProofs.rooted(~Filter.MixedCursor, ~Mixed.at, ~Union.push, ~(s => b => Filter.mixed_step(s, b)),
    ~Mixed.accepts, ~Filter.mixed_mass, ~200n, ~advance,
    ~(n => p => prefix => fits => Mixed.codec_cap_mixed_prefix_count_exact(n, p, prefix, fits)),
    n, p, prefix, word, width)


def excluded_table(+n: Nat, state: Diff.State) -> Codec.Table<n>:
  Diff.State{_, _, scan} = state
  Mixed.tree(n, scan)

def Ranked(+n: Nat, +state: Diff.State, +word: Word(n)) -> Data:
  WalkProofs.Ranks(Codec.rank(n, Diff.base_table(n, state), word),
    Walk.reference(n, excluded_table(n, state), word),
    Codec.rank(n, Diff.kept_table(n, state), word))

def ranked(+n: Nat, +state: Diff.State, +word: Word(n), +valid: DiffProofs.Valid<n, state>) ->
  Ranked(n, state, word):
  match n state word:
    case 0n Diff.State{_, _, _} WNil{}:
      WalkProofs.leaf(Diff.base(state), Diff.drop(state))
    case 1n+k Diff.State{_, _, _} WCon{False{}, tail}:
      ranked(k, Diff.step(k, state, False{}), tail, DiffProofs.descend(k, state, False{}, valid))
    case 1n+k Diff.State{_, _, _} WCon{True{}, +tail}:
      +zero = Diff.step(k, state, False{})
      +one = Diff.step(k, state, True{})
      WalkProofs.shift(Codec.rank(k, Diff.base_table(k, one), tail),
        Walk.reference(k, excluded_table(k, one), tail), Codec.rank(k, Diff.kept_table(k, one), tail),
        DiffProofs.base_count(k, zero), DiffProofs.mixed_count(k, zero), DiffProofs.kept_count(k, zero),
        DiffProofs.partition(k, zero, DiffProofs.descend(k, state, False{}, valid)),
        ranked(k, one, tail, DiffProofs.descend(k, state, True{}, valid)))

def Laws.codec_cap_mixed_native_rank_correction_exact(n, p, extra, prefix, word, width):
  +state = Diff.at(p, extra, prefix)
  +base = Codec.rank(n, Diff.base_table(n, state), word)
  +kept = Codec.rank(n, Diff.kept_table(n, state), word)
  +offset = Walk.reference(n, excluded_table(n, state), word)
  %Equal.sym(Filter.Earlier, Laws.earlier(n, Mixed.at(p, prefix), word), offset,
    Laws.codec_cap_mixed_earlier_exact(n, p, prefix, word, width)) :
      {Walk.correct(base, _) == kept : Maybe<&2, Nat>}
  WalkProofs.correction(base, offset, kept, ranked(n, state, word, DiffProofs.Valid{extra, p, prefix, width, {==}}))
