import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweepWide.bend as Production
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecWideSelectLaws.bend as Wide
import ./CodecWordPopulationLaws.bend as Words

# 399. Exact catalog weights at the shortcut and rejected prefixes

# Guarantees: the shortcut returns the exact canonical catalog weight after any fitting chronological prefix with at most four unread bits.
# Why it matters: the shortcut uses the same prefix and leaf decisions as the rest of the public counter, including terminal and rejected states.
law codec_row_sweep_public_short_catalog_weight:
  for +scalar_base: Nat
  for +base: Nat
  for +key: Catalog.Key
  for +prefix: +List<Bool>
  for +remaining: Nat
  for valid: {Catalog.valid(key) == True{} : Bool}
  for width: {Nat.add(List.length(&2,Bool,prefix),remaining) == Catalog.width(key) : Nat}
  for +short: {Nat.is_le(remaining,4n) == True{} : Bool}
  for roomy: {Nat.is_lt(16n,base) == True{} : Bool}
  -saved = Words.seen(Route.grow(prefix,Words.Root{}))
  Wide.Weight(base,11n,Production.count_at(scalar_base,Residual.rules(key),remaining,Native.reached(key,prefix)),
    Codec.count(remaining,Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved)))

# Guarantees: a fitting rejected prefix has an exact canonical zero count at every remaining length.
# Why it matters: rank and select can skip a rejected subtree without invoking any counting branch.
law codec_row_sweep_public_rejected_catalog_weight:
  for +scalar_base: Nat
  for +base: Nat
  for +key: Catalog.Key
  for +prefix: +List<Bool>
  for +remaining: Nat
  for valid: {Catalog.valid(key) == True{} : Bool}
  for width: {Nat.add(List.length(&2,Bool,prefix),remaining) == Catalog.width(key) : Nat}
  for +rejected: {Native.reached(key,prefix) == Residual.Rejected{} : Residual.State}
  -saved = Words.seen(Route.grow(prefix,Words.Root{}))
  Wide.Weight(base,11n,Production.count_at(scalar_base,Residual.rules(key),remaining,Native.reached(key,prefix)),
    Codec.count(remaining,Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved)))

# 404. Exact residual subtree at a catalog prefix

# Guarantees: native replay of any fitting chronological prefix gives exactly the original catalog subtree.
# Why it matters: the residual reference and catalog agree on each descendant count and each leaf decision.
law codec_residual_catalog_raw_prefix_tree:
  for +key: Catalog.Key
  for +prefix: +List<Bool>
  for +remaining: Nat
  for valid: {Catalog.valid(key) == True{} : Bool}
  for width: {Nat.add(List.length(&2,Bool,prefix),remaining) == Catalog.width(key) : Nat}
  -saved = Words.seen(Route.grow(prefix,Words.Root{}))
  {Residual.reference(remaining,Residual.rules(key),Native.reached(key,prefix)) ==
    Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved) : Codec.Table<remaining>}
