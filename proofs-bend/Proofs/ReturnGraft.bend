import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Return.bend as R
import ../Tetris/ReturnBank.bend as Bank
import ../Tetris/ReturnDag.bend as Dag
import ../Tetris/Equality.bend as Keys
import ./Equality.bend as Equality
import ./Policy.bend as Logic
import ./Return.bend as Verified
import ./ReturnBranches.bend as Branches
import ./ValueHorizon.bend as Horizon

# 1. Finite entry composition

def Checked(+state: G.State, +goal: R.ReturnTarget) -> Data:
  Sigma<&2, &2, R.ReturnTree, tree => {R.check(tree, goal, state) == True{} : Bool}>

def WhenDraw(drawn: Maybe<&2, G.Turn>, continuation: Type) -> Type:
  match drawn:
    case None{}: Unit
    case Some{turn}: continuation

# Follow available draws through the prefix, requiring a fresh checked tree
# from the exact complete state at each reachable finish.
def Leaves(tree: R.ReturnTree, +state: G.State, +goal: R.ReturnTarget) -> Type:
  match tree:
    case R.Finish{}: Checked(state, goal)
    case R.Respond{R.ReturnEdge{om, on, ot}, R.ReturnEdge{im, inn, it}, R.ReturnEdge{sm, sn, st},
                   R.ReturnEdge{zm, zn, zt}, R.ReturnEdge{tm, tn, tt}, R.ReturnEdge{lm, ln, lt},
                   R.ReturnEdge{jm, jn, jt}}:
      WhenDraw(G.draw(state, G.O{}), Leaves(ot, on, goal)) &
      WhenDraw(G.draw(state, G.I{}), Leaves(it, inn, goal)) &
      WhenDraw(G.draw(state, G.S{}), Leaves(st, sn, goal)) &
      WhenDraw(G.draw(state, G.Z{}), Leaves(zt, zn, goal)) &
      WhenDraw(G.draw(state, G.T{}), Leaves(tt, tn, goal)) &
      WhenDraw(G.draw(state, G.L{}), Leaves(lt, ln, goal)) &
      WhenDraw(G.draw(state, G.J{}), Leaves(jt, jn, goal))

def replace_played(+goal: R.ReturnTarget, +next: G.State, +state: G.State,
  same: {state == next : G.State}, result: Checked(next, goal)) ->
  Exists(R.ReturnTree, child => {Bool.and(Keys.state_same(state, next), R.check(child, goal, next)) == True{} : Bool}):
  (+child, checked) = result
  %Equal.sym(G.State, state, next, same) :
    Exists(R.ReturnTree, tail => {Bool.and(Keys.state_same(_, next), R.check(tail, goal, next)) == True{} : Bool})
  (child, Logic.and_intro(Keys.state_same(next, next), R.check(child, goal, next), Equality.state_refl(next), checked))

def replace_outcome(source: Type, +goal: R.ReturnTarget, +next: G.State, +actual: G.Outcome,
  valid: R.OutcomeMeaning(source, next, actual), descend: source -> Checked(next, goal)) ->
  Exists(R.ReturnTree, child => {R.outcome(next, actual, R.check(child, goal, next)) == True{} : Bool}):
  match actual:
    case G.Invalid{}: Empty.absurd(Exists(R.ReturnTree, child => {False{} == True{} : Bool}), valid)
    case G.TopOut{}: Empty.absurd(Exists(R.ReturnTree, child => {False{} == True{} : Bool}), valid)
    case G.Played{+state, lines}:
      (same, original) = valid
      replace_played(goal, next, state, same, descend(original))

def checked_edge(+move: P.AtlasMove, +next: G.State, +goal: R.ReturnTarget, +turn: G.Turn,
  result: Exists(R.ReturnTree, child => {R.outcome(next, P.play_move(turn, move), R.check(child, goal, next)) == True{} : Bool})) ->
  Exists(R.ReturnEdge, edge => {Branches.checked(goal, Some{turn}, edge) == True{} : Bool}):
  (child, checked) = result
  (R.ReturnEdge{move, next, child}, checked)

def replace_edge(source: Type, continuation: Type, +move: P.AtlasMove, +next: G.State,
  +old: R.ReturnTree, +goal: R.ReturnTarget, +drawn: Maybe<&2, G.Turn>,
  valid: R.EdgeMeaning(source, move, next, drawn), leaves: WhenDraw(drawn, continuation),
  descend: source -> continuation -> Checked(next, goal)) ->
  Exists(R.ReturnEdge, edge => {Branches.checked(goal, drawn, edge) == True{} : Bool}):
  match drawn:
    case None{}: (R.ReturnEdge{move, next, old}, {==})
    case Some{+turn}:
      checked_edge(move, next, goal, turn,
        replace_outcome(source, goal, next, P.play_move(turn, move), valid, meaning => descend(meaning)(leaves)))

def check_reply_node(+state: G.State, +goal: R.ReturnTarget,
  result: Exists(R.ReturnTree, tree => {Bank.check_row(tree, goal, state) == True{} : Bool})) -> Checked(state, goal):
  (+tree, checked) = result
  (tree, Equality.and_right(Dag.nonempty(tree), R.check(tree, goal, state), checked))

def graft(+prefix: R.ReturnTree, +middle: R.ReturnTarget, +state: G.State, +goal: R.ReturnTarget,
  meaning: R.Meaning(prefix, middle, state), leaves: Leaves(prefix, state, goal)) ->
  Checked(state, goal):
  match prefix:
    case R.Finish{}: leaves
    case R.Respond{R.ReturnEdge{+om, +on, +ot}, R.ReturnEdge{+im, +inn, +it}, R.ReturnEdge{+sm, +sn, +st},
                   R.ReturnEdge{+zm, +zn, +zt}, R.ReturnEdge{+tm, +tn, +tt}, R.ReturnEdge{+lm, +ln, +lt},
                   R.ReturnEdge{+jm, +jn, +jt}}:
      (admitted, ov, iv, sv, zv, tv, lv, jv) = meaning
      (oa, ia, sa, za, ta, la, ja) = leaves
      check_reply_node(state, goal, Branches.renewal(state, goal, (Horizon.admitted_valid(state, admitted),
        replace_edge(R.Meaning(ot, middle, on), Leaves(ot, on, goal), om, on, ot, goal, G.draw(state, G.O{}),
          ov, oa, m => c => graft(ot, middle, on, goal, m, c)),
        replace_edge(R.Meaning(it, middle, inn), Leaves(it, inn, goal), im, inn, it, goal, G.draw(state, G.I{}),
          iv, ia, m => c => graft(it, middle, inn, goal, m, c)),
        replace_edge(R.Meaning(st, middle, sn), Leaves(st, sn, goal), sm, sn, st, goal, G.draw(state, G.S{}),
          sv, sa, m => c => graft(st, middle, sn, goal, m, c)),
        replace_edge(R.Meaning(zt, middle, zn), Leaves(zt, zn, goal), zm, zn, zt, goal, G.draw(state, G.Z{}),
          zv, za, m => c => graft(zt, middle, zn, goal, m, c)),
        replace_edge(R.Meaning(tt, middle, tn), Leaves(tt, tn, goal), tm, tn, tt, goal, G.draw(state, G.T{}),
          tv, ta, m => c => graft(tt, middle, tn, goal, m, c)),
        replace_edge(R.Meaning(lt, middle, ln), Leaves(lt, ln, goal), lm, ln, lt, goal, G.draw(state, G.L{}),
          lv, la, m => c => graft(lt, middle, ln, goal, m, c)),
        replace_edge(R.Meaning(jt, middle, jn), Leaves(jt, jn, goal), jm, jn, jt, goal, G.draw(state, G.J{}),
          jv, ja, m => c => graft(jt, middle, jn, goal, m, c)))))

# Guarantees: a checked prefix into the middle target and checked continuations
# from each reachable finish give a checked entry into the final target.
# Why it matters: an opening and its handoff can be verified independently.
law compose_entry:
  for +prefix: R.ReturnTree
  for +middle: R.ReturnTarget
  for +state: G.State
  for +goal: R.ReturnTarget
  for checked: {R.check(prefix, middle, state) == True{} : Bool}
  for leaves: Leaves(prefix, state, goal)
  Checked(state, goal)
def compose_entry(prefix, middle, state, goal, checked, leaves):
  graft(prefix, middle, state, goal, Verified.sound(prefix, middle, state, checked), leaves)

def continuation_outcome(source: Type, continuation: Type, +next: G.State, +actual: G.Outcome,
  valid: R.OutcomeMeaning(source, next, actual), descend: source -> continuation) -> continuation:
  match actual:
    case G.Invalid{}: Empty.absurd(continuation, valid)
    case G.TopOut{}: Empty.absurd(continuation, valid)
    case G.Played{state, lines}:
      (same, child) = valid
      descend(child)

def continuation_edge(source: Type, continuation: Type, +move: P.AtlasMove, +next: G.State,
  +drawn: Maybe<&2, G.Turn>, valid: R.EdgeMeaning(source, move, next, drawn),
  descend: source -> continuation) -> WhenDraw(drawn, continuation):
  match drawn:
    case None{}: Unit{}
    case Some{turn}: continuation_outcome(source, continuation, next, P.play_move(turn, move), valid, descend)

type PairContinuations is Data:
  PairContinuations{first: G.State, second: G.State, goal: R.ReturnTarget,
    from_first: Checked(first, goal), from_second: Checked(second, goal)}

def pair_target(+first: G.State, +second: G.State) -> R.ReturnTarget:
  R.Atlas{[first, second]}

def pair_middle(pair: PairContinuations) -> R.ReturnTarget:
  PairContinuations{first, second, goal, from_first, from_second} = pair
  pair_target(first, second)

def pair_goal(pair: PairContinuations) -> R.ReturnTarget:
  PairContinuations{first, second, goal, from_first, from_second} = pair
  goal

def at_member(+state: G.State, +member: G.State, +goal: R.ReturnTarget,
  same: {state == member : G.State}, onward: Checked(member, goal)) -> Checked(state, goal):
  %Equal.sym(G.State, state, member, same) : Checked(_, goal)
  onward

def at_second(+state: G.State, +second: G.State, +goal: R.ReturnTarget,
  member: P.Member(state, [second]), onward: Checked(second, goal)) -> Checked(state, goal):
  match member:
    case Inl{same}: at_member(state, second, goal, same, onward)
    case Inr{absent}: Empty.absurd(Checked(state, goal), absent)

def at_pair(+state: G.State, +first: G.State, +second: G.State, +goal: R.ReturnTarget,
  member: P.Member(state, [first, second]), from_first: Checked(first, goal), from_second: Checked(second, goal)) ->
  Checked(state, goal):
  match member:
    case Inl{same}: at_member(state, first, goal, same, from_first)
    case Inr{other}: at_second(state, second, goal, other, from_second)

def pair_onward(+pair: PairContinuations, +state: G.State,
  member: {R.target(pair_middle(pair), state) == True{} : Bool}) -> Checked(state, pair_goal(pair)):
  match pair:
    case PairContinuations{+first, +second, +goal, from_first, from_second}:
      at_pair(state, first, second, goal, Logic.member_sound([first, second], state, member), from_first, from_second)

def pair_leaves(+prefix: R.ReturnTree, +state: G.State, +pair: PairContinuations,
  meaning: R.Meaning(prefix, pair_middle(pair), state)) -> Leaves(prefix, state, pair_goal(pair)):
  match prefix:
    case R.Finish{}:
      (admitted, member) = meaning
      pair_onward(pair, state, member)
    case R.Respond{R.ReturnEdge{+om, +on, +ot}, R.ReturnEdge{+im, +inn, +it}, R.ReturnEdge{+sm, +sn, +st},
                   R.ReturnEdge{+zm, +zn, +zt}, R.ReturnEdge{+tm, +tn, +tt}, R.ReturnEdge{+lm, +ln, +lt},
                   R.ReturnEdge{+jm, +jn, +jt}}:
      (admitted, ov, iv, sv, zv, tv, lv, jv) = meaning
      (continuation_edge(R.Meaning(ot, pair_middle(pair), on), Leaves(ot, on, pair_goal(pair)), om, on, G.draw(state, G.O{}),
         ov, m => pair_leaves(ot, on, pair, m)),
       continuation_edge(R.Meaning(it, pair_middle(pair), inn), Leaves(it, inn, pair_goal(pair)), im, inn, G.draw(state, G.I{}),
         iv, m => pair_leaves(it, inn, pair, m)),
       continuation_edge(R.Meaning(st, pair_middle(pair), sn), Leaves(st, sn, pair_goal(pair)), sm, sn, G.draw(state, G.S{}),
         sv, m => pair_leaves(st, sn, pair, m)),
       continuation_edge(R.Meaning(zt, pair_middle(pair), zn), Leaves(zt, zn, pair_goal(pair)), zm, zn, G.draw(state, G.Z{}),
         zv, m => pair_leaves(zt, zn, pair, m)),
       continuation_edge(R.Meaning(tt, pair_middle(pair), tn), Leaves(tt, tn, pair_goal(pair)), tm, tn, G.draw(state, G.T{}),
         tv, m => pair_leaves(tt, tn, pair, m)),
       continuation_edge(R.Meaning(lt, pair_middle(pair), ln), Leaves(lt, ln, pair_goal(pair)), lm, ln, G.draw(state, G.L{}),
         lv, m => pair_leaves(lt, ln, pair, m)),
       continuation_edge(R.Meaning(jt, pair_middle(pair), jn), Leaves(jt, jn, pair_goal(pair)), jm, jn, G.draw(state, G.J{}),
         jv, m => pair_leaves(jt, jn, pair, m)))

# Guarantees: a checked prefix into an Atlas of two states and checked handoffs
# from both states compose into a checked entry to the final target.
# Why it matters: an opening's two waypoints need only serve as handoff states.
law compose_pair_entry:
  for +prefix: R.ReturnTree
  for +state: G.State
  for +first: G.State
  for +second: G.State
  for +goal: R.ReturnTarget
  for +checked: {R.check(prefix, pair_target(first, second), state) == True{} : Bool}
  for from_first: Checked(first, goal)
  for from_second: Checked(second, goal)
  Checked(state, goal)
def compose_pair_entry(prefix, state, first, second, goal, checked, from_first, from_second):
  +pair : PairContinuations = PairContinuations{first, second, goal, from_first, from_second}
  compose_entry(prefix, pair_target(first, second), state, goal, checked,
    pair_leaves(prefix, state, pair,
      Verified.sound(prefix, pair_target(first, second), state, checked)))
