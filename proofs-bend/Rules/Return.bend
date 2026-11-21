import Base
import ../Tetris/Game.bend as G
import ./Policy.bend as P
import ./Equality.bend as E
import ./Solid.bend as S

# Proof-only targets: a supplied state family or an exhausted height boundary,
# optionally hole-free. Closure is separate; targets do not change game rules.
type ReturnTarget is Data:
  Atlas{nodes: +List<G.State>}
  Boundary{height: Nat}
  SolidBoundary{height: Nat}

type ReturnTree is Data:
  Finish{}
  Respond{o: ReturnEdge, i: ReturnEdge, s: ReturnEdge, z: ReturnEdge,
          t: ReturnEdge, l: ReturnEdge, j: ReturnEdge}

type ReturnEdge is Data:
  ReturnEdge{move: P.AtlasMove, next: G.State, child: ReturnTree}

def board_height(board: G.Board) -> Nat:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  Nat.max(Nat.max(Nat.max(Nat.max(G.height(a), G.height(b)), Nat.max(G.height(c), G.height(d))),
    Nat.max(Nat.max(G.height(e), G.height(f)), Nat.max(G.height(g), G.height(h)))), Nat.max(G.height(i), G.height(j)))

def boundary(height: Nat, state: G.State) -> Bool:
  G.State{board, remaining} = state
  Bool.and(U32.is_zero(remaining), Nat.is_le(board_height(board), height))

def state_board(state: G.State) -> G.Board:
  G.State{board,remaining} = state
  board

def target(goal: ReturnTarget, +state: G.State) -> Bool:
  match goal:
    case Atlas{nodes}: P.member(state, nodes)
    case Boundary{height}: boundary(height, state)
    case SolidBoundary{height}: Bool.and(boundary(height, state), S.columns(state_board(state)))

def all(a: Bool, b: Bool, c: Bool, d: Bool, e: Bool, f: Bool, g: Bool) -> Bool:
  Bool.and(a, Bool.and(b, Bool.and(c, Bool.and(d, Bool.and(e, Bool.and(f, g))))))

def outcome(+next: G.State, actual: G.Outcome, child: Bool) -> Bool:
  match actual:
    case G.Invalid{}: False{}
    case G.TopOut{}: False{}
    case G.Played{state, lines}: Bool.and(E.state_same(state, next), child)

def edge(+move: P.AtlasMove, +next: G.State, drawn: Maybe<&2, G.Turn>, child: Bool) -> Bool:
  match drawn:
    case None{}: True{}
    case Some{turn}: outcome(next, P.play_move(turn, move), child)

# The tree fixes a response to the current piece before any child draw is known.
# It may carry finite history memory. Unavailable choices do not play a step.
def check(tree: ReturnTree, +goal: ReturnTarget, +state: G.State) -> Bool:
  match tree:
    case Finish{}: Bool.and(P.node_valid(state), target(goal, state))
    case Respond{ReturnEdge{+om, +on, ot}, ReturnEdge{+im, +inn, it}, ReturnEdge{+sm, +sn, st},
                 ReturnEdge{+zm, +zn, zt}, ReturnEdge{+tm, +tn, tt}, ReturnEdge{+lm, +ln, lt}, ReturnEdge{+jm, +jn, jt}}:
      Bool.and(P.node_valid(state), all(
        edge(om, on, G.draw(state, G.O{}), check(ot, goal, on)),
        edge(im, inn, G.draw(state, G.I{}), check(it, goal, inn)),
        edge(sm, sn, G.draw(state, G.S{}), check(st, goal, sn)),
        edge(zm, zn, G.draw(state, G.Z{}), check(zt, goal, zn)),
        edge(tm, tn, G.draw(state, G.T{}), check(tt, goal, tn)),
        edge(lm, ln, G.draw(state, G.L{}), check(lt, goal, ln)),
        edge(jm, jn, G.draw(state, G.J{}), check(jt, goal, jn))))

def OutcomeMeaning(child: Type, +next: G.State, actual: G.Outcome) -> Type:
  match actual:
    case G.Invalid{}: Empty
    case G.TopOut{}: Empty
    case G.Played{state, lines}: {state == next : G.State} & child

def EdgeMeaning(child: Type, +move: P.AtlasMove, +next: G.State, drawn: Maybe<&2, G.Turn>) -> Type:
  match drawn:
    case None{}: Unit
    case Some{turn}: OutcomeMeaning(child, next, P.play_move(turn, move))

def Meaning(tree: ReturnTree, +goal: ReturnTarget, +state: G.State) -> Type:
  match tree:
    case Finish{}: P.Admitted(state) & {target(goal, state) == True{} : Bool}
    case Respond{ReturnEdge{+om, +on, ot}, ReturnEdge{+im, +inn, it}, ReturnEdge{+sm, +sn, st},
                 ReturnEdge{+zm, +zn, zt}, ReturnEdge{+tm, +tn, tt}, ReturnEdge{+lm, +ln, lt}, ReturnEdge{+jm, +jn, jt}}:
      P.Admitted(state) &
      EdgeMeaning(Meaning(ot, goal, on), om, on, G.draw(state, G.O{})) &
      EdgeMeaning(Meaning(it, goal, inn), im, inn, G.draw(state, G.I{})) &
      EdgeMeaning(Meaning(st, goal, sn), sm, sn, G.draw(state, G.S{})) &
      EdgeMeaning(Meaning(zt, goal, zn), zm, zn, G.draw(state, G.Z{})) &
      EdgeMeaning(Meaning(tt, goal, tn), tm, tn, G.draw(state, G.T{})) &
      EdgeMeaning(Meaning(lt, goal, ln), lm, ln, G.draw(state, G.L{})) &
      EdgeMeaning(Meaning(jt, goal, jn), jm, jn, G.draw(state, G.J{}))
