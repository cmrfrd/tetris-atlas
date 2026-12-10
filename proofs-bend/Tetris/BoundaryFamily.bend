import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./Return.bend as R
import ./Predecessor.bend as C
import ./BoundaryStates.bend as B

# A computed within-bag strategy for a family of bag-boundary boards.
# `cands` lists the moves tried for a visible turn, in order, and `mem`
# decides family membership of a board. Nothing is stored per state: the
# strategy is the first candidate whose subgame wins. The only limit is
# the game's own loss rule; no height or hole cap appears.

# One level of the game as a Boolean goal. All branches are environment
# draws, Any branches are alternative moves, and Node leaves are reached
# states that still owe the remaining levels.
type Goal is Data:
  Known{value: Bool}
  Node{state: G.State}
  All{left: Goal, right: Goal}
  Any{left: Goal, right: Goal}

# Explicit short-circuiting keeps the recursive query out of unneeded branches.
def both(first: Bool, rest: Unit -> Bool) -> Bool:
  match first:
    case True{}: rest(Unit{})
    case False{}: False{}

def either(first: Bool, rest: Unit -> Bool) -> Bool:
  match first:
    case True{}: True{}
    case False{}: rest(Unit{})

# A failed placement closes its branch; a played one owes its successor.
def outcome_goal(outcome: G.Outcome) -> Goal:
  match outcome:
    case G.Played{next, lines}: Node{next}
    case _: Known{False{}}

def reply_goal(moves: +List<P.AtlasMove>, +turn: G.Turn) -> Goal:
  match moves:
    case Nil{}: Known{False{}}
    case Con{move, rest}: Any{outcome_goal(P.play_move(turn, move)), reply_goal(rest, turn)}

# An unavailable piece imposes no obligation.
def draw_goal(~cands: G.Turn -> +List<P.AtlasMove>, drawn: Maybe<&2, G.Turn>) -> Goal:
  match drawn:
    case None{}: Known{True{}}
    case Some{+turn}: reply_goal(cands(turn), turn)

# Every piece, in the order of the return-tree responses.
def expand(~cands: G.Turn -> +List<P.AtlasMove>, +state: G.State) -> Goal:
  All{draw_goal(~cands, G.draw(state, G.O{})), All{draw_goal(~cands, G.draw(state, G.I{})),
    All{draw_goal(~cands, G.draw(state, G.S{})), All{draw_goal(~cands, G.draw(state, G.Z{})),
      All{draw_goal(~cands, G.draw(state, G.T{})), All{draw_goal(~cands, G.draw(state, G.L{})),
        draw_goal(~cands, G.draw(state, G.J{}))}}}}}}

# A final state has an exhausted bag and a board in the family.
def settled(~mem: G.Board -> Bool, state: G.State) -> Bool:
  G.State{board, remaining} = state
  Bool.and(U32.is_zero(remaining), mem(board))

def landing(~mem: G.Board -> Bool, +state: G.State) -> Bool:
  Bool.and(P.node_valid(state), settled(~mem, state))

def evaluate(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat, goal: Goal) -> Bool:
  match depth goal:
    case _ Known{bit}: bit
    case 0n Node{state}: landing(~mem, state)
    case 1n+n Node{+state}:
      both(P.node_valid(state), unit => evaluate(~cands, ~mem, n, expand(~cands, state)))
    case +n All{left, right}:
      both(evaluate(~cands, ~mem, n, left), unit => evaluate(~cands, ~mem, n, right))
    case +n Any{left, right}:
      either(evaluate(~cands, ~mem, n, left), unit => evaluate(~cands, ~mem, n, right))

# wins(0, s): s is valid, its bag is exhausted and its board is in the family.
# wins(1+n, s): s is valid and every available piece has a candidate whose
# play succeeds and whose successor wins(n).
def wins(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, depth: Nat, state: G.State) -> Bool:
  evaluate(~cands, ~mem, depth, Node{state})

# Every listed board, with an exhausted bag, wins one whole bag.
def closed(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, boards: +List<G.Board>) -> Bool:
  match boards:
    case Nil{}: True{}
    case Con{board, rest}:
      Bool.and(wins(~cands, ~mem, 7n, G.State{board, 0}), closed(~cands, ~mem, rest))

def family(boards: +List<G.Board>) -> R.ReturnTarget:
  R.Atlas{B.boundary_states(boards)}

# Ready-made parameters: every rotation at every column 0..9, and exact
# membership of the exhausted-bag state in the listed family.
def every_move(turn: G.Turn) -> +List<P.AtlasMove>:
  C.candidates()

def listed(boards: +List<G.Board>, board: G.Board) -> Bool:
  P.member(G.State{board, 0}, B.boundary_states(boards))
