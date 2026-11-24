# Pure finite replay of a seven- or nine-action bag policy.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Equality.bend as E
import ../Tetris/Policy.bend as P
import ../Tetris/Return.bend as R
import ../Tetris/ReturnDag.bend as D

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

# Rebuild one state per mask by consuming its missing pieces in a fixed order.
# The edge checks below certify that every other order reaches that same state.
def canonical_step(keep: Bool, actions: Actions, piece: G.Piece, state: Maybe<&2, G.State>) -> Maybe<&2, G.State>:
  match keep state:
    case True{} saved: saved
    case False{} None{}: None{}
    case False{} Some{current}: branch(actions, G.draw(current, piece))

def keeps(mask: U32, piece: G.Piece) -> Bool:
  U32.is_ne(U32.and(mask, G.piece_mask(piece)), 0)

def canonical(+actions: Actions, origin: G.State, +mask: U32) -> Maybe<&2, G.State>:
  before_i = canonical_step(keeps(mask, G.O{}), actions, G.O{}, Some{origin})
  before_s = canonical_step(keeps(mask, G.I{}), actions, G.I{}, before_i)
  before_z = canonical_step(keeps(mask, G.S{}), actions, G.S{}, before_s)
  before_t = canonical_step(keeps(mask, G.Z{}), actions, G.Z{}, before_z)
  before_l = canonical_step(keeps(mask, G.T{}), actions, G.T{}, before_t)
  before_j = canonical_step(keeps(mask, G.L{}), actions, G.L{}, before_l)
  canonical_step(keeps(mask, G.J{}), actions, G.J{}, before_j)

def linked(first: Maybe<&2, G.State>, second: Maybe<&2, G.State>) -> Bool:
  match first second:
    case Some{a} Some{b}: E.state_same(a, b)
    case _ _: False{}

def edge(available: Bool, +actions: Actions, origin: G.State, current: G.State, mask: U32, +piece: G.Piece) -> Bool:
  match available:
    case False{}: True{}
    case True{}:
      next_mask = U32.xor(mask, G.piece_mask(piece))
      linked(branch(actions, G.draw(current, piece)), canonical(actions, origin, next_mask))

def edges(+actions: Actions, +origin: G.State, +mask: U32, current: Maybe<&2, G.State>) -> Bool:
  match current:
    case None{}: False{}
    case Some{+state}:
      R.all(
        edge(keeps(mask, G.O{}), actions, origin, state, mask, G.O{}),
        edge(keeps(mask, G.I{}), actions, origin, state, mask, G.I{}),
        edge(keeps(mask, G.S{}), actions, origin, state, mask, G.S{}),
        edge(keeps(mask, G.Z{}), actions, origin, state, mask, G.Z{}),
        edge(keeps(mask, G.T{}), actions, origin, state, mask, G.T{}),
        edge(keeps(mask, G.L{}), actions, origin, state, mask, G.L{}),
        edge(keeps(mask, G.J{}), actions, origin, state, mask, G.J{}))

def masks(n: Nat, +actions: Actions, +origin: G.State) -> Bool:
  match n:
    case 0n: True{}
    case 1n++p:
      +mask = U32.from_nat(1n+p)
      Bool.and(edges(actions, origin, mask, canonical(actions, origin, mask)),
               masks(p, actions, origin))

def accepts_folded(+actions: Actions, +origin: G.State, +target: G.State) -> Bool:
  Bool.and(boundary(origin), Bool.and(boundary(target),
    Bool.and(linked(canonical(actions, origin, 0), Some{target}), masks(127n, actions, origin))))
