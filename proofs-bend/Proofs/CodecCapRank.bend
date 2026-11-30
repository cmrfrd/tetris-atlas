import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecDigits.bend as Digits
import ./CodecDigitsLaws.bend as Values
import ./CodecDigitSubtract.bend as Sub
import ./Arithmetic.bend as A
import ./BoardCodec.bend as Dense
import ./CodecCapDifference.bend as DifferenceProofs
import ./CodecCapDifferenceLaws.bend as Difference
import ./CodecCapEarlier.bend as EarlierProofs
import ./CodecCapEarlierLaws.bend as Earlier
import ./CodecCapRankLaws.bend as Laws
import ./CodecCapUnion.bend as UnionProofs

def Ranks(base: Maybe<&2, Nat>, earlier: Filter.Earlier, kept: Maybe<&2, Nat>) -> Data:
  match base earlier kept:
    case Some{id} Filter.Before{skipped} Some{after}: {Nat.add(skipped, after) == id : Nat}
    case _ Filter.Excluded{} None{}: Unit
    case None{} Filter.Before{_} None{}: Unit
    case _ _ _: Empty

def leaf(+base: Bool, +drop: Bool) -> Ranks(Codec.leaf_rank(base), Earlier.reference(0n, Codec.leaf(drop), WNil{}),
  Codec.leaf_rank(Bool.and(base, Bool.not(drop)))):
  match base drop:
    case True{} False{}: {==}
    case True{} True{}: Unit{}
    case False{} False{}: Unit{}
    case False{} True{}: Unit{}

def sum_shift(+b: Nat, +d: Nat, +k: Nat, +id: Nat, +skipped: Nat, +after: Nat,
  partition: {b == Nat.add(d, k) : Nat}, split: {Nat.add(skipped, after) == id : Nat}) ->
  {Nat.add(Nat.add(d, skipped), Nat.add(k, after)) == Nat.add(b, id) : Nat}:
  %Equal.sym(Nat, b, Nat.add(d, k), partition) : {Nat.add(Nat.add(d, skipped), Nat.add(k, after)) == Nat.add(_, id) : Nat}
  %split : {Nat.add(Nat.add(d, skipped), Nat.add(k, after)) == Nat.add(Nat.add(d, k), _) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(d, skipped), Nat.add(k, after)), Nat.add(d, Nat.add(skipped, Nat.add(k, after))),
    A.add_assoc(d, skipped, Nat.add(k, after))) : {_ == Nat.add(Nat.add(d, k), Nat.add(skipped, after)) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(d, k), Nat.add(skipped, after)), Nat.add(d, Nat.add(k, Nat.add(skipped, after))),
    A.add_assoc(d, k, Nat.add(skipped, after))) :
    {Nat.add(d, Nat.add(skipped, Nat.add(k, after))) == _ : Nat}
  Equal.cong(Nat, Nat, rest => Nat.add(d, rest), Nat.add(skipped, Nat.add(k, after)), Nat.add(k, Nat.add(skipped, after)),
    A.add_swap(skipped, k, after))

def shift(+base: Maybe<&2, Nat>, +earlier: Filter.Earlier, +kept: Maybe<&2, Nat>,
  +b: Nat, +d: Nat, +k: Nat, partition: {b == Nat.add(d, k) : Nat}, relation: Ranks(base, earlier, kept)) ->
  Ranks(Codec.offset(b, base), Earlier.offset(d, earlier), Codec.offset(k, kept)):
  match base earlier kept:
    case Some{id} Filter.Before{skipped} Some{after}: sum_shift(b, d, k, id, skipped, after, partition, relation)
    case _ Filter.Excluded{} None{}: Unit{}
    case None{} Filter.Before{_} None{}: Unit{}
    case Some{_} Filter.Before{_} None{}: relation
    case Some{_} Filter.Excluded{} Some{_}: relation
    case None{} Filter.Before{_} Some{_}: relation
    case None{} Filter.Excluded{} Some{_}: relation

def correction(+base: Maybe<&2, Nat>, +earlier: Filter.Earlier, +kept: Maybe<&2, Nat>, relation: Ranks(base, earlier, kept)) ->
  {Laws.correct(base, earlier) == kept : Maybe<&2, Nat>}:
  match base earlier kept:
    case Some{+id} Filter.Before{+skipped} Some{+after}:
      %relation : {Some{Nat.sub(_, skipped)} == Some{after} : Maybe<&2, Nat>}
      Equal.cong(Nat, Maybe<&2, Nat>, n => Some{n}, Nat.sub(Nat.add(skipped, after), skipped), after, Dense.shifted_sub(skipped, after))
    case _ Filter.Excluded{} None{}: {==}
    case None{} Filter.Before{_} None{}: {==}
    case Some{_} Filter.Before{_} None{}: Empty.absurd({Laws.correct(base, earlier) == kept : Maybe<&2, Nat>}, relation)
    case Some{_} Filter.Excluded{} Some{_}: Empty.absurd({Laws.correct(base, earlier) == kept : Maybe<&2, Nat>}, relation)
    case None{} Filter.Before{_} Some{_}: Empty.absurd({Laws.correct(base, earlier) == kept : Maybe<&2, Nat>}, relation)
    case None{} Filter.Excluded{} Some{_}: Empty.absurd({Laws.correct(base, earlier) == kept : Maybe<&2, Nat>}, relation)

def At(+n: Nat, +state: Difference.State, +word: Word(n)) -> Data:
  Ranks(Codec.rank(n, Difference.base_table(n, state), word),
    Earlier.reference(n, DifferenceProofs.removed_table(n, state), word),
    Codec.rank(n, Difference.keep_table(n, state), word))

def move(+n: Nat, +from: Difference.State, +to: Difference.State, +word: Word(n), same: {from == to : Difference.State},
  relation: At(n, from, word)) -> At(n, to, word):
  %same : At(n, _, word)
  relation

def rank_partition(+n: Nat, +p: Nat, +extra: Nat, +prefix: Word(p), +word: Word(n),
  +width: {Nat.add(p, n) == 200n : Nat}) -> At(n, Difference.at_prefix(p, extra, prefix), word):
  match n word:
    case 0n WNil{}:
      +state = Difference.at_prefix(p, extra, prefix)
      leaf(Difference.base_accept(state), Difference.exclusion(state))
    case 1n+k WCon{False{}, +tail}:
      +next = UnionProofs.push(p, prefix, False{})
      move(k, Difference.at_prefix(1n+p, extra, next), Difference.step(k, Difference.at_prefix(p, extra, prefix), False{}), tail,
        DifferenceProofs.prefix_step(p, k, extra, prefix, False{}),
        rank_partition(k, 1n+p, extra, next, tail, EarlierProofs.next_width(p, k, width)))
    case 1n+k WCon{True{}, +tail}:
      +state = Difference.at_prefix(p, extra, prefix)
      +zero = Difference.step(k, state, False{})
      +one = Difference.step(k, state, True{})
      +zero_prefix = UnionProofs.push(p, prefix, False{})
      +one_prefix = UnionProofs.push(p, prefix, True{})
      +next = EarlierProofs.next_width(p, k, width)
      shift(Codec.rank(k, Difference.base_table(k, one), tail),
        Earlier.reference(k, DifferenceProofs.removed_table(k, one), tail),
        Codec.rank(k, Difference.keep_table(k, one), tail),
        DifferenceProofs.base_count(k, zero), DifferenceProofs.dropped_count(k, zero), DifferenceProofs.retained_count(k, zero),
        DifferenceProofs.move_partition(k, Difference.at_prefix(1n+p, extra, zero_prefix), zero,
          DifferenceProofs.prefix_step(p, k, extra, prefix, False{}),
          DifferenceProofs.prefix_partition(k, 1n+p, extra, zero_prefix, next)),
        move(k, Difference.at_prefix(1n+p, extra, one_prefix), one, tail,
          DifferenceProofs.prefix_step(p, k, extra, prefix, True{}), rank_partition(k, 1n+p, extra, one_prefix, tail, next)))

def Laws.codec_two_cap_rank_correction_exact(n, p, extra_holes, prefix, word, width):
  +state = Difference.at_prefix(p, extra_holes, prefix)
  +base = Codec.rank(n, Difference.base_table(n, state), word)
  +kept = Codec.rank(n, Difference.keep_table(n, state), word)
  %Equal.sym(Filter.Earlier,
    Earlier.native(n, Earlier.at(p, prefix), Difference.removed_mass(state), word),
    Earlier.reference(n, DifferenceProofs.removed_table(n, state), word),
    Earlier.codec_two_cap_native_earlier_exact(n, p, prefix, word, width)) :
    {Laws.correct(base, _) == kept : Maybe<&2, Nat>}
  correction(base, Earlier.reference(n, DifferenceProofs.removed_table(n, state), word), kept,
    rank_partition(n, p, extra_holes, prefix, word, width))

def ScalarCorrection(+base: Nat, +fuel: Nat, +id: Digits.Number, +count: Nat) -> Type:
  {Values.value(base, Filter.subtract_count_at(base, id, count)) == Nat.sub(Values.value(base, id), count) : Nat}
    & Sub.Valid(base, fuel, Filter.subtract_count_at(base, id, count))

def scalar_correction(+quota: Nat, +fuel: Nat, +id: Digits.Number, +count: Nat,
  +valid: Sub.Valid(1n+quota, 2n+fuel, id),
  +small: {Nat.is_le(1n+count, Nat.mul(1n+quota, 1n+quota)) == True{} : Bool},
  +covered: {Nat.is_le(count, Values.value(1n+quota, id)) == True{} : Bool}) ->
  ScalarCorrection(1n+quota, 2n+fuel, id, count):
  match count:
    case 0n:
      +n = Values.value(1n+quota, id)
      (Equal.sym(Nat, Nat.sub(n, 0n), n, A.sub_zero(n)), valid)
    case 1n+k:
      +base = {1n+quota : Nat}
      +right = Digits.from_nat_at(base, 1n+k)
      +out = Filter.subtract_count_at(base, id, 1n+k)
      +n = Values.value(base, id)
      +lifted = Values.value(base, right)
      +used = Nat.add(lifted, 0n)
      +same = Equal.trans(Nat, used, lifted, 1n+k, A.add_zero(lifted), Values.codec_digits_lift_exact(quota, 1n+k))
      %same : {Values.value(base, out) == Nat.sub(n, _) : Nat} & Sub.Valid(base, 2n+fuel, out)
      Sub.finish_subtraction(base, 2n+fuel, out, used, n,
        Sub.restore(2n+fuel, quota, id, right, 0n, valid, Sub.scalar_valid(quota, fuel, 1n+k, small), {==},
          A.le_left(1n+k, used, n, Equal.sym(Nat, used, 1n+k, same), covered)))

def Laws.codec_cap_native_subtract_count_exact(quota, fuel, id, count, valid, small, covered):
  scalar_correction(quota, fuel, id, count, valid, small, covered)
