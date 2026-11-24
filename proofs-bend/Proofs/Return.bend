import Base
import ../Tetris/Game.bend as G
import ../Tetris/Return.bend as R
import ../Tetris/Policy.bend as P
import ../Tetris/Equality.bend as E
import ./Equality.bend as Equality
import ./Policy.bend as Policy
import ./Arithmetic.bend as A

def outcome_sound(+tree: R.ReturnTree, +goal: R.ReturnTarget, +next: G.State, +actual: G.Outcome,
  +checked: {R.outcome(next, actual, R.check(tree, goal, next)) == True{} : Bool},
  recurse: {R.check(tree, goal, next) == True{} : Bool} -> R.Meaning(tree, goal, next)) ->
  R.OutcomeMeaning(R.Meaning(tree, goal, next), next, actual):
  match actual:
    case G.Invalid{}: A.false_true(checked)
    case G.TopOut{}: A.false_true(checked)
    case G.Played{+state, lines}:
      (Equality.state_sound(state, next, Equality.and_left(E.state_same(state, next), R.check(tree, goal, next), checked)),
       recurse(Equality.and_right(E.state_same(state, next), R.check(tree, goal, next), checked)))

def edge_sound(+tree: R.ReturnTree, +goal: R.ReturnTarget, +move: P.AtlasMove, +next: G.State, +drawn: Maybe<&2, G.Turn>,
  checked: {R.edge(move, next, drawn, R.check(tree, goal, next)) == True{} : Bool},
  recurse: {R.check(tree, goal, next) == True{} : Bool} -> R.Meaning(tree, goal, next)) ->
  R.EdgeMeaning(R.Meaning(tree, goal, next), move, next, drawn):
  match drawn:
    case None{}: Unit{}
    case Some{turn}: outcome_sound(tree, goal, next, P.play_move(turn, move), checked, recurse)

def sound(+tree: R.ReturnTree, +goal: R.ReturnTarget, +state: G.State,
  +checked: {R.check(tree, goal, state) == True{} : Bool}) -> R.Meaning(tree, goal, state):
  match tree:
    case R.Finish{}:
      (Policy.node_valid_sound(state, Equality.and_left(P.node_valid(state), R.target(goal, state), checked)),
       Equality.and_right(P.node_valid(state), R.target(goal, state), checked))
    case R.Respond{R.ReturnEdge{+om, +on, +ot}, R.ReturnEdge{+im, +inn, +it}, R.ReturnEdge{+sm, +sn, +st},
                   R.ReturnEdge{+zm, +zn, +zt}, R.ReturnEdge{+tm, +tn, +tt}, R.ReturnEdge{+lm, +ln, +lt}, R.ReturnEdge{+jm, +jn, +jt}}:
      +valid = Equality.and_left(P.node_valid(state), R.all(R.edge(om, on, G.draw(state, G.O{}), R.check(ot, goal, on)), R.edge(im, inn, G.draw(state, G.I{}), R.check(it, goal, inn)), R.edge(sm, sn, G.draw(state, G.S{}), R.check(st, goal, sn)), R.edge(zm, zn, G.draw(state, G.Z{}), R.check(zt, goal, zn)), R.edge(tm, tn, G.draw(state, G.T{}), R.check(tt, goal, tn)), R.edge(lm, ln, G.draw(state, G.L{}), R.check(lt, goal, ln)), R.edge(jm, jn, G.draw(state, G.J{}), R.check(jt, goal, jn))), checked)
      +steps = Equality.and_right(P.node_valid(state), R.all(R.edge(om, on, G.draw(state, G.O{}), R.check(ot, goal, on)), R.edge(im, inn, G.draw(state, G.I{}), R.check(it, goal, inn)), R.edge(sm, sn, G.draw(state, G.S{}), R.check(st, goal, sn)), R.edge(zm, zn, G.draw(state, G.Z{}), R.check(zt, goal, zn)), R.edge(tm, tn, G.draw(state, G.T{}), R.check(tt, goal, tn)), R.edge(lm, ln, G.draw(state, G.L{}), R.check(lt, goal, ln)), R.edge(jm, jn, G.draw(state, G.J{}), R.check(jt, goal, jn))), checked)
      +eo = Equality.and_left(R.edge(om, on, G.draw(state, G.O{}), R.check(ot, goal, on)), Bool.and(R.edge(im, inn, G.draw(state, G.I{}), R.check(it, goal, inn)), Bool.and(R.edge(sm, sn, G.draw(state, G.S{}), R.check(st, goal, sn)), Bool.and(R.edge(zm, zn, G.draw(state, G.Z{}), R.check(zt, goal, zn)), Bool.and(R.edge(tm, tn, G.draw(state, G.T{}), R.check(tt, goal, tn)), Bool.and(R.edge(lm, ln, G.draw(state, G.L{}), R.check(lt, goal, ln)), R.edge(jm, jn, G.draw(state, G.J{}), R.check(jt, goal, jn))))))), steps)
      +r0 = Equality.and_right(R.edge(om, on, G.draw(state, G.O{}), R.check(ot, goal, on)), Bool.and(R.edge(im, inn, G.draw(state, G.I{}), R.check(it, goal, inn)), Bool.and(R.edge(sm, sn, G.draw(state, G.S{}), R.check(st, goal, sn)), Bool.and(R.edge(zm, zn, G.draw(state, G.Z{}), R.check(zt, goal, zn)), Bool.and(R.edge(tm, tn, G.draw(state, G.T{}), R.check(tt, goal, tn)), Bool.and(R.edge(lm, ln, G.draw(state, G.L{}), R.check(lt, goal, ln)), R.edge(jm, jn, G.draw(state, G.J{}), R.check(jt, goal, jn))))))), steps)
      +ei = Equality.and_left(R.edge(im, inn, G.draw(state, G.I{}), R.check(it, goal, inn)), Bool.and(R.edge(sm, sn, G.draw(state, G.S{}), R.check(st, goal, sn)), Bool.and(R.edge(zm, zn, G.draw(state, G.Z{}), R.check(zt, goal, zn)), Bool.and(R.edge(tm, tn, G.draw(state, G.T{}), R.check(tt, goal, tn)), Bool.and(R.edge(lm, ln, G.draw(state, G.L{}), R.check(lt, goal, ln)), R.edge(jm, jn, G.draw(state, G.J{}), R.check(jt, goal, jn)))))), r0)
      +r1 = Equality.and_right(R.edge(im, inn, G.draw(state, G.I{}), R.check(it, goal, inn)), Bool.and(R.edge(sm, sn, G.draw(state, G.S{}), R.check(st, goal, sn)), Bool.and(R.edge(zm, zn, G.draw(state, G.Z{}), R.check(zt, goal, zn)), Bool.and(R.edge(tm, tn, G.draw(state, G.T{}), R.check(tt, goal, tn)), Bool.and(R.edge(lm, ln, G.draw(state, G.L{}), R.check(lt, goal, ln)), R.edge(jm, jn, G.draw(state, G.J{}), R.check(jt, goal, jn)))))), r0)
      +es = Equality.and_left(R.edge(sm, sn, G.draw(state, G.S{}), R.check(st, goal, sn)), Bool.and(R.edge(zm, zn, G.draw(state, G.Z{}), R.check(zt, goal, zn)), Bool.and(R.edge(tm, tn, G.draw(state, G.T{}), R.check(tt, goal, tn)), Bool.and(R.edge(lm, ln, G.draw(state, G.L{}), R.check(lt, goal, ln)), R.edge(jm, jn, G.draw(state, G.J{}), R.check(jt, goal, jn))))), r1)
      +r2 = Equality.and_right(R.edge(sm, sn, G.draw(state, G.S{}), R.check(st, goal, sn)), Bool.and(R.edge(zm, zn, G.draw(state, G.Z{}), R.check(zt, goal, zn)), Bool.and(R.edge(tm, tn, G.draw(state, G.T{}), R.check(tt, goal, tn)), Bool.and(R.edge(lm, ln, G.draw(state, G.L{}), R.check(lt, goal, ln)), R.edge(jm, jn, G.draw(state, G.J{}), R.check(jt, goal, jn))))), r1)
      +ez = Equality.and_left(R.edge(zm, zn, G.draw(state, G.Z{}), R.check(zt, goal, zn)), Bool.and(R.edge(tm, tn, G.draw(state, G.T{}), R.check(tt, goal, tn)), Bool.and(R.edge(lm, ln, G.draw(state, G.L{}), R.check(lt, goal, ln)), R.edge(jm, jn, G.draw(state, G.J{}), R.check(jt, goal, jn)))), r2)
      +r3 = Equality.and_right(R.edge(zm, zn, G.draw(state, G.Z{}), R.check(zt, goal, zn)), Bool.and(R.edge(tm, tn, G.draw(state, G.T{}), R.check(tt, goal, tn)), Bool.and(R.edge(lm, ln, G.draw(state, G.L{}), R.check(lt, goal, ln)), R.edge(jm, jn, G.draw(state, G.J{}), R.check(jt, goal, jn)))), r2)
      +et = Equality.and_left(R.edge(tm, tn, G.draw(state, G.T{}), R.check(tt, goal, tn)), Bool.and(R.edge(lm, ln, G.draw(state, G.L{}), R.check(lt, goal, ln)), R.edge(jm, jn, G.draw(state, G.J{}), R.check(jt, goal, jn))), r3)
      +r4 = Equality.and_right(R.edge(tm, tn, G.draw(state, G.T{}), R.check(tt, goal, tn)), Bool.and(R.edge(lm, ln, G.draw(state, G.L{}), R.check(lt, goal, ln)), R.edge(jm, jn, G.draw(state, G.J{}), R.check(jt, goal, jn))), r3)
      +el = Equality.and_left(R.edge(lm, ln, G.draw(state, G.L{}), R.check(lt, goal, ln)), R.edge(jm, jn, G.draw(state, G.J{}), R.check(jt, goal, jn)), r4)
      +r5 = Equality.and_right(R.edge(lm, ln, G.draw(state, G.L{}), R.check(lt, goal, ln)), R.edge(jm, jn, G.draw(state, G.J{}), R.check(jt, goal, jn)), r4)
      +ej = r5
      (Policy.node_valid_sound(state, valid),
       edge_sound(ot, goal, om, on, G.draw(state, G.O{}), eo, later => sound(ot, goal, on, later)),
       edge_sound(it, goal, im, inn, G.draw(state, G.I{}), ei, later => sound(it, goal, inn, later)),
       edge_sound(st, goal, sm, sn, G.draw(state, G.S{}), es, later => sound(st, goal, sn, later)),
       edge_sound(zt, goal, zm, zn, G.draw(state, G.Z{}), ez, later => sound(zt, goal, zn, later)),
       edge_sound(tt, goal, tm, tn, G.draw(state, G.T{}), et, later => sound(tt, goal, tn, later)),
       edge_sound(lt, goal, lm, ln, G.draw(state, G.L{}), el, later => sound(lt, goal, ln, later)),
       edge_sound(jt, goal, jm, jn, G.draw(state, G.J{}), ej, later => sound(jt, goal, jn, later)))

def refills(+board: G.Board, +goal: R.ReturnTarget, +o: R.ReturnEdge, +i: R.ReturnEdge, +s: R.ReturnEdge,
  +z: R.ReturnEdge, +t: R.ReturnEdge, +l: R.ReturnEdge, +j: R.ReturnEdge) ->
  {R.check(R.Respond{o, i, s, z, t, l, j}, goal, G.State{board, 0}) == R.check(R.Respond{o, i, s, z, t, l, j}, goal, G.State{board, 127}) : Bool}:
  match o i s z t l j:
    case R.ReturnEdge{om, on, ot} R.ReturnEdge{im, inn, it} R.ReturnEdge{sm, sn, st} R.ReturnEdge{zm, zn, zt}
         R.ReturnEdge{tm, tn, tt} R.ReturnEdge{lm, ln, lt} R.ReturnEdge{jm, jn, jt}:
      {==}
