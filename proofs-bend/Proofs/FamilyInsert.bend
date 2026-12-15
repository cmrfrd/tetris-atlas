import Base
import ../Tetris/Game.bend as G
import ../Tetris/BoardSet.bend as S
import ../Tetris/BoundaryFamily.bend as F
import ./Arithmetic.bend as A
import ./Equality.bend as Equality
import ./Policy.bend as Logic
import ./FamilyShards.bend as Shards

# 08. Online policies and entry
#
# Keep the landing predicate fixed while accumulating certified starts.
# The accumulator can be a proper subset of the eventual target. Inserting
# a board only needs its own one-bag win and the prior shard evidence.

def checked_cons(~mem: G.Board -> Bool, +board: G.Board, +rest: +List<G.Board>,
  ready: {Shards.checked(~mem, S.Bucket{rest}) == True{} : Bool},
  won: {F.wins(~F.every_move, ~mem, 7n, G.State{board, 0}) == True{} : Bool}) ->
  {Shards.checked(~mem, S.Bucket{Con{board, rest}}) == True{} : Bool}:
  Logic.and_intro(F.wins(~F.every_move, ~mem, 7n, G.State{board, 0}),
    F.closed(~F.every_move, ~mem, rest), won, ready)

# A split either separates the two winning starts or keeps them together
# in the collision bucket when there are no more bits to inspect.
def checked_split(~mem: G.Board -> Bool, +fuel: Nat, +a: Bool, +b: Bool, +mask: U32,
  +old_hash: U32, +h: U32, +old: G.Board, +board: G.Board,
  ready: {Shards.checked(~mem, S.Bucket{[old]}) == True{} : Bool},
  won: {F.wins(~F.every_move, ~mem, 7n, G.State{board, 0}) == True{} : Bool}) ->
  {Shards.checked(~mem, S.split(fuel, a, b, mask, old_hash, h, old, board)) == True{} : Bool}:
  match fuel a b:
    case 0n _ _: checked_cons(~mem, board, [old], ready, won)
    case 1n+ +p False{} False{}:
      +next = U32.shl(mask)
      Shards.join_shards(~mem, S.split(p, S.bit(old_hash, next), S.bit(h, next), next, old_hash, h, old, board), S.Vacant{},
        checked_split(~mem, p, S.bit(old_hash, next), S.bit(h, next), next, old_hash, h, old, board, ready, won), {==})
    case 1n+ +p True{} True{}:
      +next = U32.shl(mask)
      Shards.join_shards(~mem, S.Vacant{}, S.split(p, S.bit(old_hash, next), S.bit(h, next), next, old_hash, h, old, board),
        {==}, checked_split(~mem, p, S.bit(old_hash, next), S.bit(h, next), next, old_hash, h, old, board, ready, won))
    case 1n+p False{} True{}:
      Shards.join_shards(~mem, S.Bucket{[old]}, S.Bucket{[board]}, ready, checked_cons(~mem, board, [], {==}, won))
    case 1n+p True{} False{}:
      Shards.join_shards(~mem, S.Bucket{[board]}, S.Bucket{[old]}, checked_cons(~mem, board, [], {==}, won), ready)

def checked_settle(~mem: G.Board -> Bool, present: Bool, +bucket: +List<G.Board>, +here: Bool,
  +mask: U32, +h: U32, +board: G.Board,
  ready: {Shards.checked(~mem, S.Bucket{bucket}) == True{} : Bool},
  won: {F.wins(~F.every_move, ~mem, 7n, G.State{board, 0}) == True{} : Bool}) ->
  {Shards.checked(~mem, S.settle(present, bucket, here, mask, h, board)) == True{} : Bool}:
  match present bucket:
    case True{} _: ready
    case False{} Nil{}: checked_cons(~mem, board, [], ready, won)
    case False{} Con{+old, Nil{}}:
      checked_split(~mem, 32n, S.bit(S.hash(old), mask), here, mask, S.hash(old), h, old, board, ready, won)
    case False{} Con{old, Con{head, tail}}:
      checked_cons(~mem, board, Con{old, Con{head, tail}}, ready, won)

def checked_insert_at(~mem: G.Board -> Bool, +root: S.BoardSet, +here: Bool, +mask: U32,
  +h: U32, +board: G.Board, +ready: {Shards.checked(~mem, root) == True{} : Bool},
  won: {F.wins(~F.every_move, ~mem, 7n, G.State{board, 0}) == True{} : Bool}) ->
  {Shards.checked(~mem, S.insert_at(root, here, mask, h, board)) == True{} : Bool}:
  match root here:
    case S.Vacant{} _: checked_cons(~mem, board, [], {==}, won)
    case S.Bucket{+bucket} _:
      checked_settle(~mem, S.bucket_has(board, bucket), bucket, here, mask, h, board, ready, won)
    case S.Fork{+zero, +one} False{}:
      +next = U32.shl(mask)
      Shards.join_shards(~mem, S.insert_at(zero, S.bit(h, next), next, h, board), one,
        checked_insert_at(~mem, zero, S.bit(h, next), next, h, board,
          Equality.and_left(Shards.checked(~mem, zero), Shards.checked(~mem, one), ready), won),
        Equality.and_right(Shards.checked(~mem, zero), Shards.checked(~mem, one), ready))
    case S.Fork{+zero, +one} True{}:
      +next = U32.shl(mask)
      Shards.join_shards(~mem, zero, S.insert_at(one, S.bit(h, next), next, h, board),
        Equality.and_left(Shards.checked(~mem, zero), Shards.checked(~mem, one), ready),
        checked_insert_at(~mem, one, S.bit(h, next), next, h, board,
          Equality.and_right(Shards.checked(~mem, zero), Shards.checked(~mem, one), ready), won))

# Guarantees: inserting a one-bag winner into a checked trie preserves certification against the same landing test.
# Why it matters: a stream of independently verified starts can build the family without replaying earlier records.
law checked_insert:
  for ~mem: G.Board -> Bool
  for +root: S.BoardSet
  for +board: G.Board
  for ready: {Shards.checked(~mem, root) == True{} : Bool}
  for won: {F.wins(~F.every_move, ~mem, 7n, G.State{board, 0}) == True{} : Bool}
  {Shards.checked(~mem, S.insert(root, board)) == True{} : Bool}
def checked_insert(mem, root, board, ready, won):
  checked_insert_at(~mem, root, S.bit(S.hash(board), 1), 1, S.hash(board), board, ready, won)

# Insertion and lookup read the same path. A hit makes settle return the
# original bucket, and each enclosing fork keeps its other child unchanged.
def present_at(+root: S.BoardSet, +here: Bool, +mask: U32, +h: U32, +board: G.Board,
  found: {S.has_at(root, here, mask, h, board) == True{} : Bool}) ->
  {S.insert_at(root, here, mask, h, board) == root : S.BoardSet}:
  match root here:
    case S.Vacant{} _:
      Empty.absurd({S.Bucket{[board]} == S.Vacant{} : S.BoardSet}, A.false_true(found))
    case S.Bucket{+bucket} _:
      Equal.cong(Bool, S.BoardSet, hit => S.settle(hit, bucket, here, mask, h, board),
        S.bucket_has(board, bucket), True{}, found)
    case S.Fork{+zero, +one} False{}:
      +next = U32.shl(mask)
      Equal.cong(S.BoardSet, S.BoardSet, child => S.Fork{child, one},
        S.insert_at(zero, S.bit(h, next), next, h, board), zero,
        present_at(zero, S.bit(h, next), next, h, board, found))
    case S.Fork{+zero, +one} True{}:
      +next = U32.shl(mask)
      Equal.cong(S.BoardSet, S.BoardSet, child => S.Fork{zero, child},
        S.insert_at(one, S.bit(h, next), next, h, board), one,
        present_at(one, S.bit(h, next), next, h, board, found))

# Guarantees: inserting a board found by the trie returns exactly the original trie.
# Why it matters: repeated records preserve the concrete tree used by the family proof.
law insert_present:
  for +root: S.BoardSet
  for +board: G.Board
  for found: {S.has(root, board) == True{} : Bool}
  {S.insert(root, board) == root : S.BoardSet}
def insert_present(root, board, found):
  present_at(root, S.bit(S.hash(board), 1), 1, S.hash(board), board, found)
