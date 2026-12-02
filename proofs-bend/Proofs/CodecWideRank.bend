import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Wide
import ./CodecDigits.bend as DigitProofs
import ./CodecDigitAddition.bend as Addition
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigitsLaws.bend as Values
import ./CodecWideRankLaws.bend as Laws
import ./CodecWideSelect.bend as SelectProofs
import ./CodecWideSelectLaws.bend as Select

def rank_offset(+quota: Nat, +weight: Digits.Number, +count: Nat, +rank: Maybe<&2, Digits.Number>,
  exact: {Values.value(1n+quota, weight) == count : Nat}) ->
  {Laws.value(1n+quota, Wide.offset_at(1n+quota, weight, rank)) == Codec.offset(count, Laws.value(1n+quota, rank)) : Maybe<&2, Nat>}:
  match rank:
    case None{}: {==}
    case Some{+id}:
      +base : Nat = 1n+quota
      +lhs = Values.value(base, Digits.add_at(base, weight, id))
      +value = Values.value(base, id)
      +partial = Nat.add(Values.value(base, weight), value)
      Equal.cong(Nat, Maybe<&2, Nat>, answer => Some{answer}, lhs, Nat.add(count, value),
        Equal.trans(Nat, lhs, partial, Nat.add(count, value),
          Values.codec_digits_add_exact(quota, weight, id),
          Equal.cong(Nat, Nat, amount => Nat.add(amount, value), Values.value(base, weight), count, exact)))

def weight_value(+base: Nat, +fuel: Nat, +mass: Digits.Number, +count: Nat,
  proof: Select.Weight(base, fuel, mass, count)) -> {Values.value(base, mass) == count : Nat}:
  (value, _) = proof
  value

def rank_leaf(+quota: Nat, +accepted: Bool) ->
  {Laws.value(1n+quota, Wide.leaf_rank(accepted)) == Codec.leaf_rank(accepted) : Maybe<&2, Nat>}:
  match accepted:
    case False{}: {==}
    case True{}: {==}

def Laws.codec_wide_native_rank_using_exact(weight, quota, fuel, n, cursor, table, word, ready):
  match n table word:
    case 0n Codec.Table{_, accept} WNil{}:
      (_, exact) = ready
      %Equal.sym(Bool, Sweep.accepts(cursor), accept, exact) :
        {Laws.value(1n+quota, Wide.leaf_rank(_)) == Codec.leaf_rank(accept) : Maybe<&2, Nat>}
      rank_leaf(quota, accept)
    case 1n+k Codec.Table{_, Codec.Fork{zero, one}} WCon{False{}, tail}:
      (_, left, _) = ready
      Laws.codec_wide_native_rank_using_exact(~weight, quota, fuel, k, Sweep.step(k, cursor, False{}), zero, tail, left)
    case 1n+k Codec.Table{_, Codec.Fork{+zero, +one}} WCon{True{}, +tail}:
      (_, left, right) = ready
      +z = Sweep.step(k, cursor, False{})
      +o = Sweep.step(k, cursor, True{})
      +mass = weight(1n+quota, k, z)
      +count = Codec.count(k, zero)
      +rank = Wide.rank_using(~weight, 1n+quota, k, o, tail)
      +raw = Laws.value(1n+quota, rank)
      +ref = Codec.rank(k, one, tail)
      weight_exact = weight_value(1n+quota, fuel, mass, count, SelectProofs.weight_using(~weight, 1n+quota, fuel, k, z, zero, left))
      Equal.trans(Maybe<&2, Nat>, Laws.value(1n+quota, Wide.offset_at(1n+quota, mass, rank)), Codec.offset(count, raw), Codec.offset(count, ref),
        rank_offset(quota, mass, count, rank, weight_exact),
        Equal.cong(Maybe<&2, Nat>, Maybe<&2, Nat>, result => Codec.offset(count, result), raw, ref,
          Laws.codec_wide_native_rank_using_exact(~weight, quota, fuel, k, o, one, tail, right)))

def Laws.codec_wide_native_rank_value_exact(weight, quota, fuel, n, cursor, table, word, ready):
  Laws.codec_wide_native_rank_using_exact(~(_ => weight), quota, fuel, n, cursor, table, word, ready)

def extend_rank(+base: Nat, +fuel: Nat, rank: Maybe<&2, Digits.Number>, valid: Laws.ValidRank(base, fuel, rank)) ->
  Laws.ValidRank(base, 1n+fuel, rank):
  match rank:
    case None{}: Unit{}
    case Some{id}: Addition.extend(base, fuel, id, valid)

def leaf_valid(+base: Nat, +fuel: Nat, accept: Bool) -> Laws.ValidRank(base, fuel, Wide.leaf_rank(accept)):
  match accept:
    case False{}: Unit{}
    case True{}: Sub.zero_valid(base, fuel)

def offset_valid(+quota: Nat, +n: Nat, +fuel: Nat, +mass: Digits.Number, +count: Nat, rank: Maybe<&2, Digits.Number>,
  positive: {Nat.is_le(1n, quota) == True{} : Bool}, weight: Select.Weight(1n+quota, fuel, mass, count),
  valid: Laws.ValidRank(1n+quota, Nat.add(n, fuel), rank)) ->
  Laws.ValidRank(1n+quota, 1n+Nat.add(n, fuel), Wide.offset_at(1n+quota, mass, rank)):
  match rank:
    case None{}: Unit{}
    case Some{id}:
      (_, fitted) = weight
      Addition.add_valid(quota, Nat.add(n, fuel), mass, id, positive,
        Addition.extend_by(n, 1n+quota, fuel, mass, fitted), valid)

def Laws.codec_wide_native_rank_using_canonical(weight, quota, fuel, n, cursor, table, word, positive, ready):
  match n table word:
    case 0n Codec.Table{_, _} WNil{}: leaf_valid(1n+quota, fuel, Sweep.accepts(cursor))
    case 1n+k Codec.Table{_, Codec.Fork{zero, _}} WCon{False{}, +tail}:
      (_, left, _) = ready
      +z = Sweep.step(k, cursor, False{})
      extend_rank(1n+quota, Nat.add(k, fuel), Wide.rank_using(~weight, 1n+quota, k, z, tail),
        Laws.codec_wide_native_rank_using_canonical(~weight, quota, fuel, k, z, zero, tail, positive, left))
    case 1n+k Codec.Table{_, Codec.Fork{+zero, one}} WCon{True{}, +tail}:
      (_, left, right) = ready
      +z = Sweep.step(k, cursor, False{})
      +o = Sweep.step(k, cursor, True{})
      offset_valid(quota, k, fuel, weight(1n+quota, k, z), Codec.count(k, zero), Wide.rank_using(~weight, 1n+quota, k, o, tail),
        positive, SelectProofs.weight_using(~weight, 1n+quota, fuel, k, z, zero, left),
        Laws.codec_wide_native_rank_using_canonical(~weight, quota, fuel, k, o, one, tail, positive, right))

def Laws.codec_wide_native_rank_canonical(weight, quota, fuel, n, cursor, table, word, positive, ready):
  Laws.codec_wide_native_rank_using_canonical(~(_ => weight), quota, fuel, n, cursor, table, word, positive, ready)
