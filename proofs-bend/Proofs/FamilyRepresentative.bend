import Base
import ../Tetris/Game.bend as G
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/Mirror.bend as M
import ./Mirror.bend as Laws
import ./MirrorLayers.bend as Layers
import ./Reflection.bend as Reflection
import ./FamilyReturn.bend as Return
import ./ReturnBranches.bend as Branches

# 08. Online policies and entry
#
# A representative need only land in the full family. Requiring a return
# to the stored half would rule out strategies allowed by reflection.
def family(~rep: G.Board -> Bool, board: G.Board) -> Bool:
  +board = board
  Bool.or(rep(board), rep(M.board(board)))

def symmetric(~rep: G.Board -> Bool, +b: G.Board) ->
  {family(~rep, M.board(b)) == family(~rep, b) : Bool}:
  Equal.trans(Bool, family(~rep, M.board(b)), Bool.or(rep(M.board(b)), rep(b)), family(~rep, b),
    Equal.cong(G.Board, Bool, x => Bool.or(rep(M.board(b)), rep(x)),
      M.board(M.board(b)), b, Laws.board_involution(b)),
    Reflection.or_comm(rep(M.board(b)), rep(b)))

def won_back(~rep: G.Board -> Bool, +b: G.Board,
  win: {F.wins(~F.every_move, ~family(~rep), 7n, G.State{M.board(b), 0}) == True{} : Bool}) ->
  {F.wins(~F.every_move, ~family(~rep), 7n, G.State{b, 0}) == True{} : Bool}:
  %Laws.board_involution(b) : {F.wins(~F.every_move, ~family(~rep), 7n, G.State{_, 0}) == True{} : Bool}
  Layers.wins_every_move_mirror(~family(~rep), ~symmetric(~rep), 7n, G.State{M.board(b), 0}, win)

def lost_back(~rep: G.Board -> Bool, +b: G.Board, bit: Bool,
  result: {F.wins(~F.every_move, ~family(~rep), 7n, G.State{M.board(b), 0}) == bit : Bool},
  bad: {F.wins(~F.every_move, ~family(~rep), 7n, G.State{b, 0}) == False{} : Bool}) ->
  {F.wins(~F.every_move, ~family(~rep), 7n, G.State{M.board(b), 0}) == False{} : Bool}:
  match bit:
    case False{}: result
    case True{}:
      Empty.absurd({F.wins(~F.every_move, ~family(~rep), 7n, G.State{M.board(b), 0}) == False{} : Bool},
        Return.contradiction(F.wins(~F.every_move, ~family(~rep), 7n, G.State{b, 0}), bad, won_back(~rep, b, result)))

def FailedRepresentative(~rep: G.Board -> Bool) -> Type:
  Exists(G.Board, b => {rep(b) == True{} : Bool} &
    {F.wins(~F.every_move, ~family(~rep), 7n, G.State{b, 0}) == False{} : Bool})

def orient(~rep: G.Board -> Bool, +b: G.Board, +left: Bool, same: {rep(b) == left : Bool},
  good: {Bool.or(left, rep(M.board(b))) == True{} : Bool},
  failed: {F.wins(~F.every_move, ~family(~rep), 7n, G.State{b, 0}) == False{} : Bool}) ->
  FailedRepresentative(~rep):
  match left:
    case True{}: (b, same, failed)
    case False{}: (M.board(b), good, lost_back(~rep, b,
      F.wins(~F.every_move, ~family(~rep), 7n, G.State{M.board(b), 0}), {==}, failed))

# Guarantees: any failed return to a mirrored family gives a failed return at a stored representative.
# Why it matters: the remaining proof need only cover one starting board per reflection pair.
law failed_representative:
  for ~rep: G.Board -> Bool
  for bad: Return.FailedReturn(~family(~rep))
  FailedRepresentative(~rep)
def failed_representative(rep, bad):
  (+b, good, failed) = bad
  orient(~rep, b, rep(b), {==}, good, failed)

# Guarantees: one opening into the family and exclusion of failed representatives imply infinite play.
# Why it matters: the opening and later bags use exactly the same symmetric landing test.
law representatives_play_forever:
  for ~rep: G.Board -> Bool
  for entry: {F.wins(~F.every_move, ~family(~rep), 7n, G.init()) == True{} : Bool}
  for refute: FailedRepresentative(~rep) -> Empty
  Branches.InfinitePlay()
def representatives_play_forever(rep, entry, refute):
  Return.no_failed_return_plays_forever(~family(~rep), entry,
    bad => refute(failed_representative(~rep, bad)))
