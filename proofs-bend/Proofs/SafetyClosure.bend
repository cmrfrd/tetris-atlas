import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C
import ../Tetris/Process.bend as T
import ../Tetris/Safety.bend as S
import ./SafetyClosureLaws.bend as Laws
import ./Safety.bend as Horizon
import ./SafetyLaws.bend as HorizonLaws
import ./ChoiceLaws.bend as ChoiceLaws
import ./Markov.bend as Markov
import ./Predecessor.bend as Control
import ./Policy.bend as Policy
import ./Equality.bend as E
import ./ChoicePrefix.bend as Choice

def valid_at(todo: +List<G.State>, +nodes: +List<G.State>, +state: G.State, member: P.Member(state, todo),
  checked: {C.check_nodes(todo, nodes) == True{} : Bool}) -> {P.node_valid(state) == True{} : Bool}:
  match todo:
    case Nil{}: Empty.absurd({P.node_valid(state) == True{} : Bool}, member)
    case Con{+head, +rest}:
      match member:
        case Inl{same}:
          +live = P.node_valid(head)
          +step = C.cpre(nodes, head)
          +later = C.check_nodes(rest, nodes)
          Choice.truth_from_equal(P.node_valid(state), live, Equal.cong(G.State, Bool, P.node_valid, state, head, same),
            E.and_left(live, step, E.and_left(Bool.and(live, step), later, checked)))
        case Inr{found}:
          +live = P.node_valid(head)
          +step = C.cpre(nodes, head)
          +later = C.check_nodes(rest, nodes)
          valid_at(rest, nodes, state, found, E.and_right(Bool.and(live, step), later, checked))

def at_outcome(+nodes: +List<G.State>, +depth: Nat, outcome: G.Outcome, admitted: P.GoodOutcome(nodes, outcome),
  onward: @+state:G.State -> {P.member(state, nodes) == True{} : Bool} -> {T.survives(depth, state) == True{} : Bool}) ->
  {T.reaches(~Nat, ~T.survives, depth, outcome) == True{} : Bool}:
  match outcome:
    case G.Invalid{}: Empty.absurd({False{} == True{} : Bool}, admitted)
    case G.TopOut{}: Empty.absurd({False{} == True{} : Bool}, admitted)
    case G.Played{next, lines}: onward(next, admitted)

def Next(+nodes: +List<G.State>, +depth: Nat) -> Type:
  @+state:G.State -> {P.member(state, nodes) == True{} : Bool} -> {T.survives(depth, state) == True{} : Bool}

def close_replies(+nodes: +List<G.State>, +depth: Nat, +turn: G.Turn, moves: +List<P.AtlasMove>,
  admitted: C.HasMove(moves, nodes, turn),
  onward: Next(nodes, depth)) ->
  {T.some_reply(T.replies(~Nat, ~T.survives, moves, depth, turn)) == True{} : Bool}:
  match moves:
    case Nil{}: Empty.absurd({False{} == True{} : Bool}, admitted)
    case Con{+move, +rest}:
      match admitted:
        case Inl{chosen}:
          +head = T.reaches(~Nat, ~T.survives, depth, P.play_move(turn, move))
          +tail = T.some_reply(T.replies(~Nat, ~T.survives, rest, depth, turn))
          Choice.or_left(head, tail, at_outcome(nodes, depth, P.play_move(turn, move), chosen, onward))
        case Inr{other}:
          +head = T.reaches(~Nat, ~T.survives, depth, P.play_move(turn, move))
          +tail = T.some_reply(T.replies(~Nat, ~T.survives, rest, depth, turn))
          Choice.or_right(head, tail, close_replies(nodes, depth, turn, rest, other, onward))

def join_draw(+nodes: +List<G.State>, +depth: Nat, draw: Maybe<&2, G.Turn>, +rows: +List<+List<Bool>>,
  ready: C.DrawHasMove(nodes, draw), tail: {T.can_stay(rows) == True{} : Bool},
  onward: Next(nodes, depth)) ->
  {T.can_stay(T.add_draw(~Nat, ~T.survives, depth, draw, rows)) == True{} : Bool}:
  match draw:
    case None{}: tail
    case Some{+turn}:
      Policy.and_intro(T.some_reply(T.replies(~Nat, ~T.survives, C.candidates(), depth, turn)), T.can_stay(rows),
        close_replies(nodes, depth, turn, C.candidates(), ready, onward), tail)

def after_draws(+nodes: +List<G.State>, +state: G.State, +n: Nat, ready: C.Meaning(nodes, state),
  o: Next(nodes, n), i: Next(nodes, n), s: Next(nodes, n), z: Next(nodes, n), t: Next(nodes, n),
  l: Next(nodes, n), j: Next(nodes, n)) ->
  {T.can_stay(T.table(~Nat, ~T.survives, G.pieces(), n, state)) == True{} : Bool}:
  (a,b,c,d,e,f,g) = ready
  join_draw(nodes, n, G.draw(state, G.O{}), T.table(~Nat, ~T.survives, [G.I{},G.S{},G.Z{},G.T{},G.L{},G.J{}], n, state), a,
    join_draw(nodes, n, G.draw(state, G.I{}), T.table(~Nat, ~T.survives, [G.S{},G.Z{},G.T{},G.L{},G.J{}], n, state), b,
      join_draw(nodes, n, G.draw(state, G.S{}), T.table(~Nat, ~T.survives, [G.Z{},G.T{},G.L{},G.J{}], n, state), c,
        join_draw(nodes, n, G.draw(state, G.Z{}), T.table(~Nat, ~T.survives, [G.T{},G.L{},G.J{}], n, state), d,
          join_draw(nodes, n, G.draw(state, G.T{}), T.table(~Nat, ~T.survives, [G.L{},G.J{}], n, state), e,
            join_draw(nodes, n, G.draw(state, G.L{}), T.table(~Nat, ~T.survives, [G.J{}], n, state), f,
              join_draw(nodes, n, G.draw(state, G.J{}), [], g, {==}, j), l), t), z), s), i), o)

def closed_reference(+depth: Nat, +nodes: +List<G.State>, +state: G.State,
  +closed: {C.closed(nodes) == True{} : Bool}, +included: {P.member(state, nodes) == True{} : Bool}) ->
  {T.survives(depth, state) == True{} : Bool}:
  match depth:
    case 0n: valid_at(nodes, nodes, state, Policy.member_sound(nodes, state, included), closed)
    case 1n+n:
      +valid = P.node_valid(state)
      +rows = T.can_stay(T.table(~Nat, ~T.survives, G.pieces(), n, state))
      ready = Control.sound(nodes, state,
        Markov.checked_at(nodes, nodes, state, closed, Policy.member_sound(nodes, state, included)))
      Choice.truth_from_equal(T.survives(1n+n, state), Bool.and(valid, rows),
        ChoiceLaws.choice_horizon_step(n, state),
        Policy.and_intro(valid, rows, valid_at(nodes, nodes, state, Policy.member_sound(nodes, state, included), closed),
          after_draws(nodes, state, n, ready,
            +child => member => closed_reference(n, nodes, child, closed, member),
            +child => member => closed_reference(n, nodes, child, closed, member),
            +child => member => closed_reference(n, nodes, child, closed, member),
            +child => member => closed_reference(n, nodes, child, closed, member),
            +child => member => closed_reference(n, nodes, child, closed, member),
            +child => member => closed_reference(n, nodes, child, closed, member),
            +child => member => closed_reference(n, nodes, child, closed, member))))

def Laws.safety_closed_horizon(nodes, state, depth, closed, member):
  Choice.truth_from_equal(S.survives(~Unit, ~(unit => P.node_valid), depth, Unit{}, state), T.survives(depth, state),
    HorizonLaws.safety_exact(depth, state), closed_reference(depth, nodes, state, closed, member))

def checked_outcome(+nodes: +List<G.State>, +depth: Nat, outcome: G.Outcome,
  closed: {C.closed(nodes) == True{} : Bool}, arrives: P.GoodOutcome(nodes, outcome)) ->
  {Horizon.canonical(depth, T.outcome_choice(outcome)) == True{} : Bool}:
  match outcome:
    case G.Invalid{}: Empty.absurd({Horizon.canonical(depth, T.Known{False{}}) == True{} : Bool}, arrives)
    case G.TopOut{}: Empty.absurd({Horizon.canonical(depth, T.Known{False{}}) == True{} : Bool}, arrives)
    case G.Played{next, lines}: Laws.safety_closed_horizon(nodes, next, depth, closed, arrives)

def Laws.safety_closed_move(nodes, turn, move, depth, closed, arrives):
  checked_outcome(nodes, depth, P.play_move(turn, move), closed, arrives)
