import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/BoardSet.bend as S
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/Invariant.bend as Inv
import ../Tetris/StrategyTable.bend as T
import ./Arithmetic.bend as A
import ./Equality.bend as Equality
import ./Policy.bend as Logic
import ./BoardSet.bend as BoardLaws
import ./BoundaryFamily.bend as Family
import ./FamilyEntry.bend as Entry
import ./EveryMove.bend as Every
import ./StrategyTable.bend as Table
import ./ReturnBranches.bend as Branches

# 08. Online policies and entry
#
# Use a BoardSet trie as the shard tree. Each Bucket holds the starts
# assigned to one shard. A successful lookup follows just one path and
# compares all ten columns at the leaf. Even a malformed partition cannot
# admit a board on a hash match alone.
#
# Keep the landing test fixed at S.has(root, ...) throughout the tree.
# Assemble evidence with candidate_shard or table_shard at each Bucket,
# {==} at Vacant and join_shards at each Fork. The local strategies may
# disagree on shared turns. Widening to every_move lets the existing
# extractor choose a single winning reply in its fixed candidate order.

def checked(~mem: G.Board -> Bool, shards: S.BoardSet) -> Bool:
  match shards:
    case S.Vacant{}: True{}
    case S.Bucket{starts}: F.closed(~F.every_move, ~mem, starts)
    case S.Fork{zero, one}: Bool.and(checked(~mem, zero), checked(~mem, one))

# Guarantees: a local strategy winning one bag from every start into the shared target certifies the bucket.
# Why it matters: distinct shards can supply distinct candidate functions.
law candidate_shard:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~mem: G.Board -> Bool
  for +starts: +List<G.Board>
  for closed: {F.closed(~cands, ~mem, starts) == True{} : Bool}
  {checked(~mem, S.Bucket{starts}) == True{} : Bool}
def candidate_shard(cands, mem, starts, closed):
  Every.closed_every_move(~cands, ~mem, starts, closed)

# Guarantees: a table accepted against the shared target certifies a shard if it contains every local boundary root.
# Why it matters: within-bag states and replies can stay in their own table even when the next bag starts in a different shard.
law table_shard:
  for ~table: T.Table
  for ~mem: G.Board -> Bool
  for +starts: +List<G.Board>
  for accepted: {T.check(~mem, table) == True{} : Bool}
  for rooted: {T.roots(table, starts) == True{} : Bool}
  {checked(~mem, S.Bucket{starts}) == True{} : Bool}
def table_shard(table, mem, starts, accepted, rooted):
  candidate_shard(~T.moves(table), ~mem, starts,
    Table.table_closed(~table, ~mem, starts, accepted, rooted))

# Guarantees: two subtrees certified against the same target certify their parent.
# Why it matters: joining shards needs neither a joined table nor a new check of their starts.
law join_shards:
  for ~mem: G.Board -> Bool
  for +zero: S.BoardSet
  for +one: S.BoardSet
  for left: {checked(~mem, zero) == True{} : Bool}
  for right: {checked(~mem, one) == True{} : Bool}
  {checked(~mem, S.Fork{zero, one}) == True{} : Bool}
def join_shards(mem, zero, one, left, right):
  Logic.and_intro(checked(~mem, zero), checked(~mem, one), left, right)

# For a named subtree, compare its definition to the constructor first.
# Comparing checked(~mem, name()) with checked(~mem, S.Fork{...}) directly
# can unfold the all-moves search before the checker sees the same trie.
#
# Guarantees: a proof for a subtree also applies to an equal subtree with the same landing test.
# Why it matters: generated names can share checked branches without evaluating all their moves again.
law named_shards:
  for ~mem: G.Board -> Bool
  for +parts: S.BoardSet
  for +name: S.BoardSet
  for same: {parts == name : S.BoardSet}
  for ready: {checked(~mem, parts) == True{} : Bool}
  {checked(~mem, name) == True{} : Bool}
def named_shards(mem, parts, name, same, ready):
  %same : {checked(~mem, _) == True{} : Bool}
  ready

# Follow the same branch as has_at. At a Bucket only the local list is needed.
def lookup_wins(~mem: G.Board -> Bool, +shards: S.BoardSet, +here: Bool, +mask: U32,
  +hash: U32, +board: G.Board, ready: {checked(~mem, shards) == True{} : Bool},
  found: {S.has_at(shards, here, mask, hash, board) == True{} : Bool}) ->
  {F.wins(~F.every_move, ~mem, 7n, G.State{board, 0}) == True{} : Bool}:
  match shards here:
    case S.Vacant{} _:
      Empty.absurd({F.wins(~F.every_move, ~mem, 7n, G.State{board, 0}) == True{} : Bool}, A.false_true(found))
    case S.Bucket{+starts} _:
      Entry.closed_member_wins(~F.every_move, ~mem, starts, board, ready,
        BoardLaws.bucket_sound(starts, board, found))
    case S.Fork{+zero, +one} False{}:
      lookup_wins(~mem, zero, S.bit(hash, U32.shl(mask)), U32.shl(mask), hash, board,
        Equality.and_left(checked(~mem, zero), checked(~mem, one), ready), found)
    case S.Fork{+zero, +one} True{}:
      lookup_wins(~mem, one, S.bit(hash, U32.shl(mask)), U32.shl(mask), hash, board,
        Equality.and_right(checked(~mem, zero), checked(~mem, one), ready), found)

# Guarantees: when every shard targets the root, every board accepted at the root wins one whole bag back into it.
# Why it matters: coverage and the one-bag invariant follow from local checks alone, without enumerating the root.
law shards_step:
  for ~root: S.BoardSet
  for ready: {checked(~(board => S.has(root, board)), root) == True{} : Bool}
  Inv.Step(~F.every_move, ~(board => S.has(root, board)))
def shards_step(root, ready):
  +board => found => lookup_wins(~(b => S.has(root, b)), root,
    S.bit(S.hash(board), 1), 1, S.hash(board), board, ready, found)

# The finite bank needs a list as a witness. Use S.boards(root) symbolically,
# proving closure with an arbitrary suffix so the checker need not compute
# that list or compare differently associated concatenations.
def bucket_onto_closed(~mem: G.Board -> Bool, +starts: +List<G.Board>, +rest: +List<G.Board>,
  +ready: {F.closed(~F.every_move, ~mem, starts) == True{} : Bool},
  later: {F.closed(~F.every_move, ~mem, rest) == True{} : Bool}) ->
  {F.closed(~F.every_move, ~mem, S.bucket_onto(starts, rest)) == True{} : Bool}:
  match starts:
    case Nil{}: later
    case Con{+board, +tail}:
      +win = F.wins(~F.every_move, ~mem, 7n, G.State{board, 0})
      +others = F.closed(~F.every_move, ~mem, tail)
      Logic.and_intro(win, F.closed(~F.every_move, ~mem, S.bucket_onto(tail, rest)),
        Equality.and_left(win, others, ready),
        bucket_onto_closed(~mem, tail, rest, Equality.and_right(win, others, ready), later))

def shards_onto_closed(~mem: G.Board -> Bool, +shards: S.BoardSet, +rest: +List<G.Board>,
  +ready: {checked(~mem, shards) == True{} : Bool},
  later: {F.closed(~F.every_move, ~mem, rest) == True{} : Bool}) ->
  {F.closed(~F.every_move, ~mem, S.boards_onto(shards, rest)) == True{} : Bool}:
  match shards:
    case S.Vacant{}: later
    case S.Bucket{starts}: bucket_onto_closed(~mem, starts, rest, ready, later)
    case S.Fork{+zero, +one}:
      shards_onto_closed(~mem, zero, S.boards_onto(one, rest),
        Equality.and_left(checked(~mem, zero), checked(~mem, one), ready),
        shards_onto_closed(~mem, one, rest,
          Equality.and_right(checked(~mem, zero), checked(~mem, one), ready), later))

# Guarantees: if the trie admits the empty board and all shards target that trie, one bank and entry survive every legal draw prefix.
# Why it matters: this assembles independent one-bag checks and derives entry from the actual new game.
law sharded_family_plays_forever:
  for ~root: S.BoardSet
  for +ready: {checked(~(board => S.has(root, board)), root) == True{} : Bool}
  for start: {S.has(root, G.empty()) == True{} : Bool}
  Branches.InfinitePlay()
def sharded_family_plays_forever(root, ready, start):
  Family.boundary_family_plays_forever(~F.every_move, ~(board => S.has(root, board)), ~S.boards(root),
    ~(+board => found => BoardLaws.has_sound(root, board, found)),
    shards_onto_closed(~(board => S.has(root, board)), root, [], ready, {==}),
    Entry.entry_from_boundary(~F.every_move, ~(board => S.has(root, board)),
      shards_step(~root, ready)(G.empty(), start)))
