import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweepWide.bend as Production
import ./CodecPrefixFrameLaws.bend as Frame
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecWideSelectLaws.bend as Wide
import ./CodecWordPopulationLaws.bend as Words

# 403. Public scalar catalog weights at raw prefixes

def Count(+key: Catalog.Key,+prefix: +List<Bool>,+remaining: Nat) -> Nat:
  +saved = Words.seen(Route.grow(prefix,Words.Root{}))
  Codec.count(remaining,Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved))

def Weight(+base: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+remaining: Nat) -> Data:
  Wide.Weight(base,11n,
    Production.count_at(base,Residual.rules(key),remaining,Native.reached(key,prefix)),
    Count(key,prefix,remaining))

# Guarantees: every fitting chronological prefix with at most 47 unread bits gives the exact canonical catalog weight.
# Why it matters: the public shortcut and both scalar routes yield the same interval counts required by rank and select.
law codec_row_sweep_public_scalar_prefix_weight:
  for +key: Catalog.Key
  for +prefix: +List<Bool>
  for +remaining: Nat
  for +valid: {Catalog.valid(key) == True{} : Bool}
  for +fits: {Nat.add(Frame.length(prefix),remaining) == Catalog.width(key) : Nat}
  for small: {Nat.is_le(remaining,47n) == True{} : Bool}
  Weight(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),key,prefix,remaining)
