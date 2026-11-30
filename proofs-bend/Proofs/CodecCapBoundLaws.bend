import Base
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecCapPrefix.bend as Prefix

# 71. Native two-cap exclusion count width

def buckets(a: Nat, b: Nat, c: Nat) -> Filter.BucketCursor:
  Filter.Buckets{Prefix.start(20n, a, 10n), Prefix.start(20n, b, 10n), Prefix.start(20n, c, 10n)}

type RootBound<-cursor: Filter.BucketCursor, -upper: Nat, -lower: Nat> is Data:
  Bounded{proof: {Nat.is_le(1n+Filter.family_mass(cursor),
    Nat.mul(Digits.radix_at(upper, lower), Digits.radix_at(upper, lower))) == True{} : Bool}}

# Guarantees: the two-cap exclusion at the production root fits in two native radix digits.
# Why it matters: the filtered selection walk can lift every descendant exclusion count without losing its exact value.
law codec_two_cap_root_fits_two_digits:
  RootBound<Filter.family_start(), Digits.upper_quota(), Digits.lower_quota()>

type MixedRootBound<-cursor: Filter.MixedCursor, -upper: Nat, -lower: Nat> is Data:
  MixedBounded{proof: {Nat.is_le(1n+Filter.mixed_mass(cursor),
    Nat.mul(Digits.radix_at(upper, lower), Digits.radix_at(upper, lower))) == True{} : Bool}}

# Guarantees: the mixed root's six-bucket count also fits in two native radix digits.
# Why it matters: the native selection walk can lift mixed-family removal counts without widening its accumulator.
law codec_mixed_cap_root_fits_two_digits:
  MixedRootBound<Filter.mixed_start(), Digits.upper_quota(), Digits.lower_quota()>
