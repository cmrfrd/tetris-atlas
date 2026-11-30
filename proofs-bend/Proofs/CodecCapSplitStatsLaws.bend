import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapSplitPhysicalLaws.bend as Split
import ./CodecCapStatsLaws.bend as Stats

# 78. Structural inclusion of split-hole exclusions

# Guarantees: every word accepted by a full-height split bucket satisfies the actual catalog's structural rule for any cap of at least two holes.
# Why it matters: subtracting this bucket's count removes only catalog entries.
law codec_cap_split_inside_catalog:
  for +bucket: Board.Bucket
  for +word: Word(200n)
  for +extra: Nat
  for accepted: {Split.accepts(bucket, word) == True{} : Bool}
  {Catalog.structural(Stats.carrier_key(2n+extra), Codec.collect(200n, [], word)) == True{} : Bool}
