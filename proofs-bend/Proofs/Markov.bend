import Base
import ./MarkovLaws.bend as Laws
import ../Tetris/Game.bend as G
import ../Tetris/History.bend as H
import ../Tetris/State.bend as R
import ../Tetris/Predecessor.bend as C
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ./Predecessor.bend as Control
import ./Policy.bend as Policy
import ./Equality.bend as E
import ./Arithmetic.bend as A
import ./Bag.bend as Bag

def splice(+prefix: +List<H.PlayRecord>, +suffix: +List<H.PlayRecord>, +start: G.State,
  +shared: G.State, +end: G.State, before: H.GameHistory(prefix, start, shared),
  after: H.GameHistory(suffix, shared, end)) ->
  H.GameHistory(List.append(&2, H.PlayRecord, prefix, suffix), start, end):
  match prefix:
    case Nil{}:
      %Equal.sym(G.State, start, shared, before) : H.GameHistory(suffix, _, end)
      after
    case Con{H.PlayRecord{piece, rotation, column, +next, lines}, +rest}:
      (played, remaining) = before
      (played, splice(rest, suffix, next, shared, end, remaining, after))

def choose_branch(+first: P.AtlasMove, +rest: +List<P.AtlasMove>, +nodes: +List<G.State>, +turn: G.Turn,
  good: Bool, aligned: {P.good_outcome(nodes, P.play_move(turn, first)) == good : Bool},
  exists_move: {Bool.or(good, C.some_move(rest, nodes, turn)) == True{} : Bool},
  recurse: {C.some_move(rest, nodes, turn) == True{} : Bool} ->
    P.GoodOutcome(nodes, P.play_move(turn, C.first_in_set(rest, nodes, turn)))) ->
  P.GoodOutcome(nodes, P.play_move(turn, P.choose_if(first, unit => C.first_in_set(rest, nodes, turn), good))):
  match good:
    case True{}: Policy.outcome_sound(nodes, P.play_move(turn, first), aligned)
    case False{}: recurse(exists_move)

def first_sound(+moves: +List<P.AtlasMove>, +nodes: +List<G.State>, +turn: G.Turn,
  exists_move: {C.some_move(moves, nodes, turn) == True{} : Bool}) ->
  P.GoodOutcome(nodes, P.play_move(turn, C.first_in_set(moves, nodes, turn))):
  match moves:
    case Nil{}: Empty.absurd(P.GoodOutcome(nodes, P.play_move(turn, C.first_in_set(Nil{}, nodes, turn))), A.false_true(exists_move))
    case Con{+first, +rest}:
      choose_branch(first, rest, nodes, turn, P.good_outcome(nodes, P.play_move(turn, first)), {==}, exists_move,
        found => first_sound(rest, nodes, turn, found))

def checked_at(+todo: +List<G.State>, +nodes: +List<G.State>, +state: G.State,
  checked: {C.check_nodes(todo, nodes) == True{} : Bool}, member: P.Member(state, todo)) ->
  {C.cpre(nodes, state) == True{} : Bool}:
  match todo:
    case Nil{}: Empty.absurd({C.cpre(nodes, state) == True{} : Bool}, member)
    case Con{+first, +rest}:
      match member:
        case Inl{same}:
          %Equal.sym(G.State, state, first, same) : {C.cpre(nodes, _) == True{} : Bool}
          E.and_right(P.node_valid(first), C.cpre(nodes, first),
            E.and_left(Bool.and(P.node_valid(first), C.cpre(nodes, first)), C.check_nodes(rest, nodes), checked))
        case Inr{later}:
          checked_at(rest, nodes, state,
            E.and_right(Bool.and(P.node_valid(first), C.cpre(nodes, first)), C.check_nodes(rest, nodes), checked), later)

def drawn_step(+nodes: +List<G.State>, +drawn: Maybe<&2, G.Turn>, allowed: C.DrawHasMove(nodes, drawn)) ->
  P.StepGood(nodes, V.step(~List<&2, G.State>, ~C.choose_in_set, nodes, drawn)):
  match drawn:
    case None{}: Unit{}
    case Some{+turn}:
      first_sound(C.candidates(), nodes, turn, Control.moves_complete(C.candidates(), nodes, turn, allowed))

def closed_step(+nodes: +List<G.State>, +state: G.State, +piece: G.Piece,
  checked: {C.closed(nodes) == True{} : Bool}, member: {P.member(state, nodes) == True{} : Bool}) ->
  P.StepGood(nodes, V.step(~List<&2, G.State>, ~C.choose_in_set, nodes, G.draw(state, piece))):
  local = Control.sound(nodes, state, checked_at(nodes, nodes, state, checked, Policy.member_sound(nodes, state, member)))
  drawn_step(nodes, G.draw(state, piece),
    Bag.piece_case(current => C.DrawHasMove(nodes, G.draw(state, current)), piece, local))

def prefix_safe(+pieces: +List<G.Piece>, +nodes: +List<G.State>, +state: G.State,
  +checked: {C.closed(nodes) == True{} : Bool}, member: {P.member(state, nodes) == True{} : Bool}) ->
  {V.run(~List<&2, G.State>, ~C.choose_in_set, nodes, pieces)(state) == True{} : Bool}:
  match pieces:
    case Nil{}: {==}
    case Con{+piece, +rest}:
      Policy.resume_sound(V.run(~List<&2, G.State>, ~C.choose_in_set, nodes, rest), nodes,
        V.step(~List<&2, G.State>, ~C.choose_in_set, nodes, G.draw(state, piece)),
        closed_step(nodes, state, piece, checked, member),
        next => included => prefix_safe(rest, nodes, next, checked, included))

def Laws.markov_same_state_same_step(left, right, piece, rotation, column, same):
  +exact = E.state_sound(left, right, same)
  (Equal.cong(G.State, Maybe<&2, G.Turn>, state => G.draw(state, piece), left, right, exact),
   Equal.cong(G.State, G.Outcome, state => R.play_draw(G.draw(state, piece), rotation, column), left, right, exact))

def Laws.markov_history_splice(prefix, suffix, start, shared, end, before, after):
  splice(prefix, suffix, start, shared, end, before, after)

def Laws.markov_selector_closed_step(nodes, state, piece, checked, member):
  closed_step(nodes, state, piece, checked, member)

def Laws.markov_positional_from_closed(nodes, start, pieces, checked, member):
  prefix_safe(pieces, nodes, start, checked, member)
