import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ./CodecPrefixFrameLaws.bend as Frame
import ./CodecPublicPrefixLaws.bend as Raw

# 412. Exact catalog counts at all public prefixes

# Guarantees: every fitting chronological prefix of a valid catalog key returns the exact canonical weight of its catalog subtree.
# Why it matters: native rank and select can rely on the public counter at every descendant, including both tracked and unrestricted wide suffixes.
law codec_row_sweep_public_prefix_weight:
  for +key: Catalog.Key
  for +prefix: +List<Bool>
  for +n: Nat
  for +valid: {Catalog.valid(key) == True{} : Bool}
  for +fits: {Nat.add(Frame.length(prefix),n) == Catalog.width(key) : Nat}
  Raw.Weight(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),key,prefix,n)
