import Base
import ./CodecDifference.bend as Difference
import ./CodecQuery.bend as Query
import ./CodecStateDifferenceLaws.bend as Laws

def Laws.codec_state_difference_partition(D, step, base, drop, Valid, descend, inside, n, state, valid):
  match n:
    case 0n: Difference.leaf_subset(base(state), drop(state), yes => inside(state, valid, yes))
    case 1n+k:
      +zero = step(k, state, False{})
      +one = step(k, state, True{})
      +zl = Laws.count_of(~D, ~step, ~base, k, zero)
      +ol = Laws.count_of(~D, ~step, ~base, k, one)
      +zd = Laws.count_of(~D, ~step, ~drop, k, zero)
      +od = Laws.count_of(~D, ~step, ~drop, k, one)
      +zk = Laws.count_of(~D, ~step, ~(s => Laws.keep_state(~D, ~base, ~drop, s)), k, zero)
      +ok = Laws.count_of(~D, ~step, ~(s => Laws.keep_state(~D, ~base, ~drop, s)), k, one)
      +l = Laws.codec_state_difference_partition(~D, ~step, ~base, ~drop, ~Valid, ~descend, ~inside,
        k, zero, descend(k, state, False{}, valid))
      +r = Laws.codec_state_difference_partition(~D, ~step, ~base, ~drop, ~Valid, ~descend, ~inside,
        k, one, descend(k, state, True{}, valid))
      Equal.trans(Nat, Nat.add(zl, ol), Nat.add(Nat.add(zd, zk), Nat.add(od, ok)),
        Nat.add(Nat.add(zd, od), Nat.add(zk, ok)),
        Query.sum_exact(zl, ol, Nat.add(zd, zk), Nat.add(od, ok), l, r), Difference.regroup(zd, zk, od, ok))
