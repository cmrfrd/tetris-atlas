import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapPrefix.bend as Prefix
import ../Tetris/CodecCounting.bend as Counting
import ./CodecCapLanguageLaws.bend as Normal
import ./CodecCapBoardLaws.bend as Board

# 74. Split-hole two-cap prefix counts

def step_at(n: Nat, cursor: Prefix.Cursor, bit: Bool) -> Prefix.Cursor:
  Prefix.split_step(cursor, bit)

def tree(+n: Nat, cursor: Prefix.Cursor) -> Codec.Table<n>:
  Counting.expand(~Prefix.Cursor, ~step_at, ~Prefix.accept, n, cursor)

def read(+p: Nat, +cursor: Prefix.Cursor, word: Word(p)) -> Prefix.Cursor:
  match p word:
    case 0n WNil{}: cursor
    case 1n+k WCon{bit, tail}: read(k, Prefix.split_step(cursor, bit), tail)

# Guarantees: swapping the role bit permutes the two children where it applies and preserves the number of accepted completions.
# Why it matters: the split-hole cursor can reuse the same arithmetic counts without a second set of weight formulas.
law codec_cap_split_count_equal:
  for +n: Nat
  for +cursor: Prefix.Cursor
  {Codec.count(n, tree(n, cursor)) == Codec.count(n, Normal.tree(n, cursor)) : Nat}

# Guarantees: the initialized split-hole cursor gives the exact number of completions at every prefix.
# Why it matters: a later filtered codec can use its counts directly for dense rank and select.
law codec_cap_split_prefix_count_exact:
  for +rows: Nat
  for +hole: Nat
  for +columns: Nat
  for +p: Nat
  for +n: Nat
  for +word: Word(p)
  for +fits: {Nat.is_le(2n+hole, rows) == True{} : Bool}
  for width: {Nat.mul(columns, rows) == Nat.add(p, n) : Nat}
  {Prefix.mass(read(p, Prefix.start(rows, hole, columns), word)) ==
    Codec.count(n, tree(n, read(p, Prefix.start(rows, hole, columns), word))) : Nat}

# Guarantees: the actual full-height split-hole cursor accepts exactly the words of the split whole-column grammar.
# Why it matters: the result exposes the two cap shapes on the original word without inspecting the native bit walk.
law codec_cap_split_board_acceptance_exact:
  for +columns: Nat
  for +bucket: Board.Bucket
  for +word: Word(Nat.mul(columns, 20n))
  {Prefix.accept(read(Nat.mul(columns, 20n), Prefix.start(20n, Board.highest(bucket), columns), word)) ==
    Board.phase_accepts(Board.parse_mode(columns, bucket, True{}, Board.start(), word)) : Bool}
