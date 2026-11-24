# Pure finite replay of a seven- or nine-action bag policy.
import Base
import ../Tetris/Game.bend as G
import ../Rules/Equality.bend as E
import ../Rules/Policy.bend as P
import ../Rules/ReturnDag.bend as D

# The two additional actions are used only when the other piece remains.
# Setting an additional action equal to its base action gives a fixed plan.
type Actions is Data:
  Actions{o: Nat, i: Nat, s: Nat, z: Nat, t: Nat, l: Nat, j: Nat,
    l_with_j: Nat, j_with_l: Nat}

def paired(first: Nat, second: Nat, accompanied: Bool) -> Nat:
  match accompanied:
    case False{}: first
    case True{}: second

def code(actions: Actions, remaining: U32, piece: G.Piece) -> Nat:
  Actions{o, i, s, z, t, l, j, l_with_j, j_with_l} = actions
  match piece:
    case G.O{}: o
    case G.I{}: i
    case G.S{}: s
    case G.Z{}: z
    case G.T{}: t
    case G.L{}: paired(l, l_with_j, U32.is_ne(U32.and(remaining, 64), 0))
    case G.J{}: paired(j, j_with_l, U32.is_ne(U32.and(remaining, 32), 0))

def successor(outcome: G.Outcome) -> Maybe<&2, G.State>:
  match outcome:
    case G.Invalid{}: None{}
    case G.TopOut{}: None{}
    case G.Played{state, lines}: Some{state}

def check_code(valid: Bool, turn: G.Turn, code: Nat) -> Maybe<&2, G.State>:
  match valid:
    case False{}: None{}
    case True{}: successor(P.play_move(turn, D.move(code)))

def respond(actions: Actions, +turn: G.Turn) -> Maybe<&2, G.State>:
  G.Turn{board, remaining, current} = turn
  +selected = code(actions, remaining, current)
  check_code(Nat.is_lt(selected, 40n), turn, selected)

def branch(actions: Actions, turn: Maybe<&2, G.Turn>) -> Maybe<&2, G.State>:
  match turn:
    case None{}: None{}
    case Some{value}: respond(actions, value)

def tally(next: Maybe<&2, G.State>, follow: G.State -> Nat) -> Nat:
  match next:
    case None{}: 0n
    case Some{state}: follow(state)

def one_if(equal: Bool) -> Nat:
  match equal:
    case True{}: 1n
    case False{}: 0n

def sum_counts(o: Nat, i: Nat, s: Nat, z: Nat, t: Nat, l: Nat, j: Nat) -> Nat:
  Nat.add(o, Nat.add(i, Nat.add(s, Nat.add(z, Nat.add(t, Nat.add(l, j))))))

def count(depth: Nat, +actions: Actions, +state: G.State, +target: G.State) -> Nat:
  match depth:
    case 0n: one_if(E.state_same(state, target))
    case 1n++rest:
      sum_counts(
        tally(branch(actions, G.draw(state, G.O{})), next => count(rest, actions, next, target)),
        tally(branch(actions, G.draw(state, G.I{})), next => count(rest, actions, next, target)),
        tally(branch(actions, G.draw(state, G.S{})), next => count(rest, actions, next, target)),
        tally(branch(actions, G.draw(state, G.Z{})), next => count(rest, actions, next, target)),
        tally(branch(actions, G.draw(state, G.T{})), next => count(rest, actions, next, target)),
        tally(branch(actions, G.draw(state, G.L{})), next => count(rest, actions, next, target)),
        tally(branch(actions, G.draw(state, G.J{})), next => count(rest, actions, next, target)))

def boundary(+state: G.State) -> Bool:
  G.State{board, mask} = state
  Bool.and(U32.is_zero(mask), P.node_valid(state))

def accepts(actions: Actions, +origin: G.State, +target: G.State) -> Bool:
  Bool.and(boundary(origin), Bool.and(boundary(target),
    Nat.is_eq(5040n, count(7n, actions, origin, target))))
