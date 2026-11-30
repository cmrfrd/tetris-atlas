import Base
import ../Tetris/CodecCapPrefix.bend as Prefix
import ./CodecCapLanguageLaws.bend as Language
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

def read_root(+p: Nat, +bucket: Board.Bucket, word: Word(p)) -> Prefix.Cursor:
  +y = Board.highest(bucket)
  Prefix.Cursor{20n, y, Language.read_prefix(p, 20n, y, Language.initial_scan(20n, y, 10n), word)}

def accepts_suffix(+n: Nat, +cursor: Prefix.Cursor, word: Word(n)) -> Bool:
  Prefix.Cursor{+rows, +hole, scan} = cursor
  Prefix.accept(Prefix.Cursor{rows, hole, Language.read_prefix(n, rows, hole, scan, word)})

# Guarantees: after any 10x20 prefix, no continuation can be accepted by two ordered buckets.
# Why it matters: the bucket masses remain disjoint at each branch queried by encoding or decoding.
law codec_cap_prefix_buckets_disjoint:
  for +p: Nat
  for +n: Nat
  for +low: Board.Bucket
  for +high: Board.Bucket
  for +prefix: Word(p)
  for +tail: Word(n)
  for width: {Nat.add(p, n) == 200n : Nat}
  for ordered: {earlier(low, high) == True{} : Bool}
  {Bool.and(accepts_suffix(n, read_root(p, low, prefix), tail),
    accepts_suffix(n, read_root(p, high, prefix), tail)) == False{} : Bool}
