import Base
import ../Tetris/Game.bend as G
import ../Tetris/BoardSet.bend as S
import ../Tetris/BoundaryFamily.bend as F
import ../Proofs/FamilyRepresentative.bend as Reps
import ../Proofs/FamilyShards.bend as Shards
import ../Proofs/FamilyInsert.bend as Insert
import ../Proofs/FamilyShardCover.bend as Cover
import ../Proofs/FamilyDraw.bend as Step
import ../Proofs/FamilyCache.bend as Cache
import ../Proofs/FamilyEntry.bend as Entry

# Two starts with different first hash bits. Keep their boards abstract
# until the last step. Unpacking a win after substituting a literal can
# make the checker try to evaluate the entire seven-draw game.
#
# The opening uses G.init() with a full bag. A later start uses an
# exhausted bag. Transport the former to the latter convention before
# joining. Both records must land in the very same reflected family.
def align(~mem: G.Board -> Bool, +want: G.State, +have: G.State, same: {want == have : G.State},
  won: Cache.Won(~mem, 7n, have)) -> Cache.Won(~mem, 7n, want):
  %Equal.sym(G.State, want, have, same) : Cache.Won(~mem, 7n, _)
  won

def refill(~mem: G.Board -> Bool, +board: G.Board, +first: G.State, same: {G.State{board, 127} == first : G.State},
  won: Cache.Won(~mem, 7n, first)) ->
  {F.wins(~F.every_move, ~mem, 7n, G.State{board, 0}) == True{} : Bool}:
  Equal.trans(Bool, F.wins(~F.every_move, ~mem, 7n, G.State{board, 0}),
    F.wins(~F.every_move, ~mem, 7n, G.State{board, 127}), True{},
    Equal.sym(Bool, F.wins(~F.every_move, ~mem, 7n, G.State{board, 127}),
      F.wins(~F.every_move, ~mem, 7n, G.State{board, 0}),
      Entry.fresh_bag(~F.every_move, ~mem, 6n, board)),
    align(~mem, G.State{board, 127}, first, same, won))

def pair(~rep: G.Board -> Bool, +a: G.Board, +b: G.Board, +first: G.State,
  same: {G.State{a, 127} == first : G.State}, +query: G.Board,
  left: Cache.Won(~Reps.family(~rep), 7n, first),
  right: Cache.Won(~Reps.family(~rep), 7n, G.State{b, 0}),
  found: {Cover.contains(S.Fork{S.Bucket{[a]}, S.Bucket{[b]}}, query) == True{} : Bool}) ->
  Cache.Won(~Reps.family(~rep), 7n, G.State{query, 0}):
  Cover.covered_start_wins(~rep, S.Fork{S.Bucket{[a]}, S.Bucket{[b]}}, query,
    Shards.join_shards(~Reps.family(~rep), S.Bucket{[a]}, S.Bucket{[b]},
      Insert.checked_cons(~Reps.family(~rep), a, [], {==}, refill(~Reps.family(~rep), a, first, same, left)),
      Insert.checked_cons(~Reps.family(~rep), b, [], {==}, Step.unpack(~Reps.family(~rep), G.State{b, 0}, right))),
    found)
