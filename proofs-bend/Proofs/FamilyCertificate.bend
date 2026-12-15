import Base
import ../Tetris/Game.bend as G
import ../Tetris/BoardSet.bend as S
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/LayeredFamily.bend as L
import ../Tetris/MirrorLayers.bend as ML
import ../Tetris/FamilyCache.bend as C
import ../Tetris/FamilyStream.bend as R
import ../Tetris/FamilyCoverage.bend as Cover
import ../Tetris/FamilyCertificate.bend as Cert
import ./FamilyCoverage.bend as Scan
import ./Equality.bend as Equality
import ./FamilyInsert.bend as Insert
import ./Arithmetic.bend as A
import ./LayeredFamily.bend as Layered
import ./MirrorLayers.bend as Mirror
import ./ReturnBranches.bend as Branches
import ./CodecArrayUpdate.bend as U
import ./FamilyStream.bend as Replay
import ./FamilyShards.bend as Shards

# 08. Online policies and entry
#
# An accepted prefix certifies exactly the trie built from its records.
# The next record must prove a one-bag win against the same immutable
# target. No decoding, hashing or file ordering assumption occurs here.

def Ready(~tree: U.Tree<U32>, +root: S.BoardSet) -> Data:
  {Shards.checked(~(b => Replay.member(tree, b)), root) == True{} : Bool}

def Valid(~tree: U.Tree<U32>, +root: S.BoardSet, -batch: Cert.Batch) -> Type:
  @-Post: (Cert.Batch -> Type) -> Post(Cert.Rejected{}) ->
    (@+stats: R.Stats -> Ready(~tree, root) -> Post(Cert.Collected{U.build(U32, tree), root, stats})) ->
    Post(batch)

def reject(~tree: U.Tree<U32>, +root: S.BoardSet) -> Valid(~tree, root, Cert.Rejected{}):
  Post => no => yes => no

def seven(~tree: U.Tree<U32>, +board: G.Board, +n: Nat, depth: {n == 7n : Nat},
  won: Replay.Won(~tree, n, G.State{board, 0})) -> Replay.Won(~tree, 7n, G.State{board, 0}):
  %depth : Replay.Won(~tree, _, G.State{board, 0})
  won

def collect(~tree: U.Tree<U32>, +root: S.BoardSet, +board: G.Board, +n: Nat, depth: {n == 7n : Nat},
  ready: Ready(~tree, root), +cache: U.Tree<C.Cache>, moves: +List<U32>, +stats: R.Stats,
  won: Replay.Won(~tree, n, G.State{board, 0})) ->
  Valid(~tree, S.insert(root, board),
    Cert.collect(root, board, R.Live{U.build(U32, tree), U.build(C.Cache, cache), moves, stats})):
  match moves:
    case Nil{}: Post => no => yes => yes(stats,
      Insert.checked_insert(~(b => Replay.member(tree, b)), root, board, ready, seven(~tree, board, n, depth, won)))
    case Con{code, rest}: reject(~tree, S.insert(root, board))

def add(~tree: U.Tree<U32>, +root: S.BoardSet, +board: G.Board, +n: Nat, depth: {n == 7n : Nat},
  +moves: +List<U32>, +stats: R.Stats, ready: Ready(~tree, root)) ->
  Valid(~tree, S.insert(root, board),
    Cert.add(n, Cert.Record{board, moves}, Cert.Collected{U.build(U32, tree), root, stats})):
  +state = {G.State{board,0} : G.State}
  started = Replay.initial(~tree, n, state, moves, stats, U.snapshot(C.Cache, Array.new(C.Cache, 11n, C.Cold{})))
  started(walk => Valid(~tree, S.insert(root, board), Cert.collect(root, board, walk)),
    reject(~tree, S.insert(root, board)), +cache => +rest => +after => trusted => won =>
      collect(~tree, root, board, n, depth, ready, cache, rest, after, won))

# Guarantees: every accepted record extends a checked trie without changing the landing table.
# Why it matters: the file reader can pass records in any order, retaining only the current trie.
law streamed_roots_checked:
  for ~tree: U.Tree<U32>
  for +n: Nat
  for +depth: {n == 7n : Nat}
  for records: +List<Cert.Record>
  for +root: S.BoardSet
  for -batch: Cert.Batch
  for trusted: Valid(~tree, root, batch)
  Valid(~tree, Cert.roots_of(records, root), Cert.replay(n, records, batch))
def streamed_roots_checked(tree, n, depth, records, root, batch, trusted):
  match records:
    case Nil{}: trusted
    case Con{Cert.EndFile{}, +tail}:
      next = trusted(b => Valid(~tree, root, Cert.add(n, Cert.EndFile{}, b)),
        reject(~tree, root), +stats => ready => Post => no => yes => yes(R.initial(), ready))
      streamed_roots_checked(~tree, n, depth, tail, root, Cert.add(n, Cert.EndFile{}, batch), next)
    case Con{Cert.Record{+board, +moves}, +tail}:
      -after = Cert.add(n, Cert.Record{board, moves}, batch)
      next = trusted(b => Valid(~tree, S.insert(root, board), Cert.add(n, Cert.Record{board, moves}, b)),
        reject(~tree, S.insert(root, board)),
        +stats => ready => add(~tree, root, board, n, depth, moves, stats, ready))
      streamed_roots_checked(~tree, n, depth, tail, S.insert(root, board), after, next)

def Results(~tree: U.Tree<U32>, +root: S.BoardSet, +cols: Nat) -> Data:
  Sigma<&2,&2,Ready(~tree, root), _ =>
    Sigma<&2,&2,{S.has(root, G.empty()) == True{} : Bool}, _ =>
      {Cover.covers_at(cols, U.build(U32, tree), root) == True{} : Bool}>>

def finish(~tree: U.Tree<U32>, +root: S.BoardSet, +cols: Nat, -batch: Cert.Batch,
  valid: Valid(~tree, root, batch), ok: {Cert.finish(cols, batch) == True{} : Bool}) ->
  Results(~tree, root, cols):
  +present = S.has(root, G.empty())
  +covered = Cover.covers_at(cols, U.build(U32, tree), root)
  valid(b => {Cert.finish(cols, b) == True{} : Bool} -> Results(~tree, root, cols),
    bad => Empty.absurd(Results(~tree, root, cols), A.false_true(bad)),
    +stats => ready => +yes => (ready, Equality.and_left(present, covered, yes),
      Equality.and_right(present, covered, yes)))(ok)

def replay(~tree: U.Tree<U32>, +n: Nat, depth: {n == 7n : Nat}, +cols: Nat, +records: +List<Cert.Record>,
  ok: {Cert.test(n, cols, U.build(U32, tree), records) == True{} : Bool}) ->
  Results(~tree, Cert.roots_of(records, S.empty()), cols):
  -start = {Cert.Collected{U.build(U32, tree), S.empty(), R.initial()} : Cert.Batch}
  finish(~tree, Cert.roots_of(records, S.empty()), cols, Cert.replay(n, records, start),
    streamed_roots_checked(~tree, n, depth, records, S.empty(), start, Post => no => yes => yes(R.initial(), {==})), ok)

# The bitset can use any layout. A false positive matters only if it
# names a board outside the represented set and its reflection.
def Scanned(~tree: U.Tree<U32>, ~root: S.BoardSet) -> Data:
  Sigma<&2,&2,Nat, n => Sigma<&2,&2,{n == 10n : Nat}, _ =>
    {Cover.covers_at(n, U.build(U32, tree), root) == True{} : Bool}>>

def inclusion(~tree: U.Tree<U32>, ~root: S.BoardSet, scanned: Scanned(~tree, ~root)) ->
  @+board: G.Board -> {Replay.member(tree, board) == True{} : Bool} -> {ML.either_side([root], board) == True{} : Bool}:
  (+n, depth, yes) = scanned
  +board => found => Scan.family_scan_covers(~tree, root, n, depth, yes, board, found)

def handoffs(~tree: U.Tree<U32>, ~root: S.BoardSet, +cols: Nat, width: {cols == 10n : Nat},
  results: Results(~tree, S.insert(root, G.empty()), cols)) ->
  {ML.handoffs(~F.every_move, ~[S.insert(root, G.empty())], [S.insert(root, G.empty())]) == True{} : Bool}:
  (ready, found, covered) = results
  scanned = {(cols, width, covered) : Scanned(~tree, ~S.insert(root, G.empty()))}
  won = Shards.shards_onto_closed(~(b => Replay.member(tree, b)), S.insert(root, G.empty()), [], ready, {==})
  handed = Layered.widen(~F.every_move, ~(b => Replay.member(tree, b)),
    ~(b => ML.either_side([S.insert(root, G.empty())], b)),
    ~Scanned(~tree, ~S.insert(root, G.empty())), ~inclusion(~tree, ~S.insert(root, G.empty())),
    scanned, S.boards(S.insert(root, G.empty())), won)
  Mirror.handoffs_cons(~F.every_move, ~[S.insert(root, G.empty())], S.insert(root, G.empty()), [], handed, {==})

def insert_empty(~tree: U.Tree<U32>, +root: S.BoardSet, +cols: Nat, results: Results(~tree, root, cols)) ->
  Results(~tree, S.insert(root, G.empty()), cols):
  (ready, +found, covered) = results
  %Equal.sym(S.BoardSet, S.insert(root, G.empty()), root, Insert.insert_present(root, G.empty(), found)) :
    Results(~tree, _, cols)
  (ready, found, covered)

def conclude(~tree: U.Tree<U32>, ~root: S.BoardSet, +cols: Nat, width: {cols == 10n : Nat},
  results: Results(~tree, root, cols)) -> Branches.InfinitePlay():
  Mirror.mirrored_layers_play_forever(~root, ~[],
    handoffs(~tree, ~root, cols, width, insert_empty(~tree, root, cols, results)))

# Guarantees: successful replay and coverage with the seven draws and ten columns prove infinite play from empty.
# Why it matters: the trie, its entry and every return are derived from the actual accepted records.
law mirrored_streams_play_forever:
  for ~tree: U.Tree<U32>
  for ~records: +List<Cert.Record>
  for +n: Nat
  for depth: {n == 7n : Nat}
  for +cols: Nat
  for width: {cols == 10n : Nat}
  for ok: {Cert.test(n, cols, U.build(U32, tree), records) == True{} : Bool}
  Branches.InfinitePlay()
def mirrored_streams_play_forever(tree, records, n, depth, cols, width, ok):
  conclude(~tree, ~Cert.roots_of(records, S.empty()), cols, width, replay(~tree, n, depth, cols, records, ok))
