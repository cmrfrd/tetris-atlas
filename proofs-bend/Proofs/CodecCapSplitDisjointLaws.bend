import Base
import ../Tetris/CodecCapPrefix.bend as Prefix
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapDisjointLaws.bend as Original
import ./CodecCapSplitPhysicalLaws.bend as Split
import ./CodecCapSplitLaws.bend as SplitCursor

# 76. Disjointness of the split and original cap buckets

# Guarantees: a split bucket and any original bucket never accept the same word.
# Why it matters: the original family requires a completely filled cap, which the split family rejects.
law codec_cap_original_and_split_disjoint:
  for +original: Board.Bucket
  for +split: Board.Bucket
  for +word: Word(200n)
  {Bool.and(Prefix.accept(Original.read_root(200n, original, word)), Split.accepts(split, word)) == False{} : Bool}

# Guarantees: the split buckets for different highest-hole rows never accept the same word.
# Why it matters: the larger union can add all bucket masses without double counting.
law codec_cap_split_buckets_disjoint:
  for +low: Board.Bucket
  for +high: Board.Bucket
  for +word: Word(200n)
  for ordered: {Original.earlier(low, high) == True{} : Bool}
  {Bool.and(Split.accepts(high, word), Split.accepts(low, word)) == False{} : Bool}

def split_root(+p: Nat, bucket: Board.Bucket, word: Word(p)) -> Prefix.Cursor:
  SplitCursor.read(p, Prefix.start(20n, Board.highest(bucket), 10n), word)

def split_suffix(+n: Nat, cursor: Prefix.Cursor, word: Word(n)) -> Bool:
  Prefix.accept(SplitCursor.read(n, cursor, word))

# Guarantees: no suffix completes a shared prefix to a word accepted by an original and a split bucket.
# Why it matters: their exact completion counts can be added at every branch of the codec.
law codec_cap_original_and_split_prefix_disjoint:
  for +p: Nat
  for +n: Nat
  for +original: Board.Bucket
  for +split: Board.Bucket
  for +prefix: Word(p)
  for +tail: Word(n)
  for width: {Nat.add(p, n) == 200n : Nat}
  {Bool.and(Original.accepts_suffix(n, Original.read_root(p, original, prefix), tail),
    split_suffix(n, split_root(p, split, prefix), tail)) == False{} : Bool}

# Guarantees: no suffix completes a shared prefix to a word accepted by distinct split buckets.
# Why it matters: the split bucket counts can be added directly for native query paths.
law codec_cap_split_prefix_buckets_disjoint:
  for +p: Nat
  for +n: Nat
  for +low: Board.Bucket
  for +high: Board.Bucket
  for +prefix: Word(p)
  for +tail: Word(n)
  for width: {Nat.add(p, n) == 200n : Nat}
  for ordered: {Original.earlier(low, high) == True{} : Bool}
  {Bool.and(split_suffix(n, split_root(p, high, prefix), tail),
    split_suffix(n, split_root(p, low, prefix), tail)) == False{} : Bool}
