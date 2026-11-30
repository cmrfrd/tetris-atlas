import Base
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapColumnsLaws.bend as Column

# 56. Disjoint highest-hole buckets

def gapped(form: Column.Form) -> Bool:
  match form:
    case Column.GappedCap{}: True{}
    case _: False{}

def earlier(+low: Board.Bucket, +high: Board.Bucket) -> Bool:
  Nat.is_lt(Board.highest(low), Board.highest(high))

# Guarantees: a gapped cap at the lower bucket's designated row is invalid for the higher bucket.
# Why it matters: an accepted board must place a gapped cap, so the higher bucket rejects the same board.
law codec_cap_column_conflicting_hole:
  for +low: Board.Bucket
  for +high: Board.Bucket
  for +word: Word(20n)
  for ordered: {earlier(low, high) == True{} : Bool}
  for gap: {gapped(Board.classify(low, word)) == True{} : Bool}
  {Board.classify(high, word) == Column.Invalid{} : Column.Form}

# Guarantees: no whole board is accepted by two distinct fixed-highest-hole buckets in ascending order.
# Why it matters: the three counts can be added without counting a board more than once.
law codec_cap_board_buckets_disjoint:
  for +columns: Nat
  for +low: Board.Bucket
  for +high: Board.Bucket
  for +word: Word(Nat.mul(columns, 20n))
  for ordered: {earlier(low, high) == True{} : Bool}
  {Bool.and(Board.board_rule(columns, low, word), Board.board_rule(columns, high, word)) == False{} : Bool}
