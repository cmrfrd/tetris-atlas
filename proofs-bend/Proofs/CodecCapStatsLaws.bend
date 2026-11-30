import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGap.bend as Gap
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCatalog.bend as Catalog
import ./CodecCapUnionLaws.bend as Union

# 63. Structural inclusion of the production two-cap filter

def carrier_key(holes: Nat) -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{10n, 20n}, 20n, holes}

# Guarantees: every word accepted by the production exclusion also satisfies the catalog's structural board rule, for every applicable hole cap.
# Why it matters: subtracting the filter count removes an actual subset of the base codec at every prefix.
law codec_two_cap_filter_inside_catalog:
  for +word: Word(200n)
  for +extra_holes: Nat
  for accepted: {Union.accepts_family(Union.read_family(200n, Filter.family_start(), word)) == True{} : Bool}
  {Catalog.structural(carrier_key(2n+extra_holes), Codec.collect(200n, [], word)) == True{} : Bool}
