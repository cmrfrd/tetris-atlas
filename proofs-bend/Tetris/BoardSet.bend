import Base
import ./Game.bend as G
import ./Equality.bend as E
import ./Policy.bend as P

# A persistent set of boards: a binary trie over the bits of a 32-bit board
# hash, with leaf compression. A path reads hash bit 0 first, then bit 1, and
# so on. An empty slot is Vacant; a Bucket holds whole boards and normally
# exactly one; a Fork splits on the current hash bit.
#
#   Fork ── bit 0 ──┬── 0: Bucket[b1]
#                   └── 1: Fork ── bit 1 ──┬── 0: Vacant
#                                           └── 1: Fork ...
#
# Inserting into a one-board bucket pushes both boards down until their hash
# bits differ. Only boards with the same 32-bit hash end in a shared bucket.
# Every lookup ends with an exact ten-column comparison, so the hash affects
# speed only, never the answer.
type BoardSet is Data:
  Vacant{}
  Bucket{boards: +List<G.Board>}
  Fork{zero: BoardSet, one: BoardSet}

# A cheap hash: no multiplication, since the checker evaluates U32 words bit
# by bit. Each step is h * 8 + (h xor column), built from shifts, one add and
# one xor; the odd factor keeps every column in the low bits the trie reads
# first, and the final fold brings the high bits down. The same mixing step
# hashes strategy-table keys in StrategyTable.bend.
def fold(+h: U32, column: U32) -> U32:
  U32.add(U32.shl(U32.shl(U32.shl(h))), U32.xor(h, column))

def hash(board: G.Board) -> U32:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  +x = fold(fold(fold(fold(fold(fold(fold(fold(fold(fold(0, a), b), c), d), e), f), g), h), i), j)
  U32.xor(x, U32.shrn(x, 16n))

# The hash bit selected by a one-hot mask. After 32 levels the mask is zero.
def bit(h: U32, mask: U32) -> Bool:
  Bool.not(U32.is_zero(U32.and(h, mask)))

def bucket_has(+board: G.Board, bucket: +List<G.Board>) -> Bool:
  match bucket:
    case Nil{}: False{}
    case Con{head, tail}: P.member_next(E.board_same(board, head), unit => bucket_has(board, tail))

# `here` is bit(h, mask) for the queried board, passed in so a Fork matches on it.
def has_at(set: BoardSet, here: Bool, +mask: U32, +h: U32, +board: G.Board) -> Bool:
  match set here:
    case Vacant{} _: False{}
    case Bucket{bucket} _: bucket_has(board, bucket)
    case Fork{zero, one} False{}:
      +next = U32.shl(mask)
      has_at(zero, bit(h, next), next, h, board)
    case Fork{zero, one} True{}:
      +next = U32.shl(mask)
      has_at(one, bit(h, next), next, h, board)

# Separate two boards held at the same position until their hash bits differ.
# With no fuel left, both stay in one bucket.
def split(fuel: Nat, old_bit: Bool, new_bit: Bool, +mask: U32, +old_hash: U32, +new_hash: U32,
  +old: G.Board, +new: G.Board) -> BoardSet:
  match fuel old_bit new_bit:
    case 0n _ _: Bucket{[new, old]}
    case 1n+p False{} False{}:
      +next = U32.shl(mask)
      Fork{split(p, bit(old_hash, next), bit(new_hash, next), next, old_hash, new_hash, old, new), Vacant{}}
    case 1n+p True{} True{}:
      +next = U32.shl(mask)
      Fork{Vacant{}, split(p, bit(old_hash, next), bit(new_hash, next), next, old_hash, new_hash, old, new)}
    case 1n+p False{} True{}: Fork{Bucket{[old]}, Bucket{[new]}}
    case 1n+p True{} False{}: Fork{Bucket{[new]}, Bucket{[old]}}

def spill_one(rest: +List<G.Board>, +old: G.Board, here: Bool, +mask: U32, +h: U32, +board: G.Board) -> BoardSet:
  match rest:
    case Nil{}:
      +old_hash = hash(old)
      split(32n, bit(old_hash, mask), here, mask, old_hash, h, old, board)
    case Con{head, tail}: Bucket{Con{board, Con{old, Con{head, tail}}}}

def spill(bucket: +List<G.Board>, here: Bool, +mask: U32, +h: U32, +board: G.Board) -> BoardSet:
  match bucket:
    case Nil{}: Bucket{[board]}
    case Con{old, rest}: spill_one(rest, old, here, mask, h, board)

def settle(present: Bool, bucket: +List<G.Board>, here: Bool, +mask: U32, +h: U32, +board: G.Board) -> BoardSet:
  match present:
    case True{}: Bucket{bucket}
    case False{}: spill(bucket, here, mask, h, board)

def insert_at(set: BoardSet, here: Bool, +mask: U32, +h: U32, +board: G.Board) -> BoardSet:
  match set here:
    case Vacant{} _: Bucket{[board]}
    case Bucket{+bucket} _: settle(bucket_has(board, bucket), bucket, here, mask, h, board)
    case Fork{zero, one} False{}:
      +next = U32.shl(mask)
      Fork{insert_at(zero, bit(h, next), next, h, board), one}
    case Fork{zero, one} True{}:
      +next = U32.shl(mask)
      Fork{zero, insert_at(one, bit(h, next), next, h, board)}

def empty() -> BoardSet:
  Vacant{}

def has_hashed(set: BoardSet, +h: U32, +board: G.Board) -> Bool:
  has_at(set, bit(h, 1), 1, h, board)

def has(set: BoardSet, +board: G.Board) -> Bool:
  has_hashed(set, hash(board), board)

def insert_hashed(set: BoardSet, +h: U32, +board: G.Board) -> BoardSet:
  insert_at(set, bit(h, 1), 1, h, board)

def insert(set: BoardSet, +board: G.Board) -> BoardSet:
  insert_hashed(set, hash(board), board)

def bucket_onto(bucket: +List<G.Board>, rest: +List<G.Board>) -> +List<G.Board>:
  match bucket:
    case Nil{}: rest
    case Con{head, tail}: Con{head, bucket_onto(tail, rest)}

# Every stored board, zero side first, in front of `rest`.
def boards_onto(set: BoardSet, rest: +List<G.Board>) -> +List<G.Board>:
  match set:
    case Vacant{}: rest
    case Bucket{bucket}: bucket_onto(bucket, rest)
    case Fork{zero, one}: boards_onto(zero, boards_onto(one, rest))

def boards(set: BoardSet) -> +List<G.Board>:
  boards_onto(set, [])

def fill(list: +List<G.Board>, set: BoardSet) -> BoardSet:
  match list:
    case Nil{}: set
    case Con{board, rest}: fill(rest, insert(set, board))

def from_list(list: +List<G.Board>) -> BoardSet:
  fill(list, Vacant{})

def size_onto(set: BoardSet, acc: Nat) -> Nat:
  match set:
    case Vacant{}: acc
    case Bucket{bucket}: Nat.add(List.length(&2, G.Board, bucket), acc)
    case Fork{zero, one}: size_onto(zero, size_onto(one, acc))

# Number of stored boards.
def size(set: BoardSet) -> Nat:
  size_onto(set, 0n)
