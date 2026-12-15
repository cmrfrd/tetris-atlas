import Base
import ../Tetris/Game.bend as G
import ../Tetris/BoardSet.bend as S
import ../Tetris/Mirror.bend as M
import ../Tetris/BoundaryFamily.bend as F
import ./FamilyShards.bend as Shards
import ./FamilyRepresentative.bend as Reps
import ./FamilyReturn.bend as Return

# 08. Online policies and entry
#
# Keep the trie a term argument. A proof joining two buckets can build a
# new root from its board arguments even before those boards are concrete.
def contains(+root: S.BoardSet, +board: G.Board) -> Bool:
  Bool.or(S.has(root, board), S.has(root, M.board(board)))

def by_side(~rep: G.Board -> Bool, +root: S.BoardSet, +board: G.Board, +left: Bool,
  ready: {Shards.checked(~Reps.family(~rep), root) == True{} : Bool},
  same: {S.has(root, board) == left : Bool},
  found: {Bool.or(left, S.has(root, M.board(board))) == True{} : Bool}) ->
  {F.wins(~F.every_move, ~Reps.family(~rep), 7n, G.State{board, 0}) == True{} : Bool}:
  match left:
    case True{}:
      Shards.lookup_wins(~Reps.family(~rep), root, S.bit(S.hash(board), 1), 1, S.hash(board), board, ready, same)
    case False{}:
      +other = M.board(board)
      Reps.won_back(~rep, board,
        Shards.lookup_wins(~Reps.family(~rep), root, S.bit(S.hash(other), 1), 1, S.hash(other), other, ready, found))

# Guarantees: a hit in either orientation of a checked start trie wins one bag back into the shared family.
# Why it matters: the diagram and record files can choose opposite orientations of the same board.
law covered_start_wins:
  for ~rep: G.Board -> Bool
  for +root: S.BoardSet
  for +board: G.Board
  for ready: {Shards.checked(~Reps.family(~rep), root) == True{} : Bool}
  for found: {contains(root, board) == True{} : Bool}
  {F.wins(~F.every_move, ~Reps.family(~rep), 7n, G.State{board, 0}) == True{} : Bool}
def covered_start_wins(rep, root, board, ready, found):
  by_side(~rep, root, board, S.has(root, board), ready, {==}, found)

# Guarantees: if checked starts cover every admitted representative up to reflection, none can fail.
# Why it matters: this is the return premise of the frozen opening and first-loss theorems.
law covered_representatives_return:
  for ~rep: G.Board -> Bool
  for +root: S.BoardSet
  for ready: {Shards.checked(~Reps.family(~rep), root) == True{} : Bool}
  for cover: @+b: G.Board -> {rep(b) == True{} : Bool} -> {contains(root, b) == True{} : Bool}
  for bad: Reps.FailedRepresentative(~rep)
  Empty
def covered_representatives_return(rep, root, ready, cover, bad):
  (+board, good, failed) = bad
  Return.contradiction(F.wins(~F.every_move, ~Reps.family(~rep), 7n, G.State{board, 0}), failed,
    covered_start_wins(~rep, root, board, ready, cover(board, good)))
