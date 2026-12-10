import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./Process.bend as T
import ./Safety.bend as S

def allowed(~D: Data, ~admit: D -> G.State -> Bool, ctx: D, +state: G.State) -> Bool:
  Bool.and(P.node_valid(state), admit(ctx, state))

# Intermediate states must satisfy the arena. The final state must
# additionally match a complete state in the current boundary family.
def evaluate(~D: Data, ~admit: D -> G.State -> Bool, +steps: Nat, tree: T.Choice, +ctx: D,
  +target: +List<G.State>) -> Bool:
  match steps tree:
    case _ T.Known{value}: value
    case 0n T.Follow{+state}: S.both(allowed(~D, ~admit, ctx, state), unit => P.member(state, target))
    case 1n+rest T.Follow{+state}:
      S.both(allowed(~D, ~admit, ctx, state), unit => evaluate(~D, ~admit, rest, S.choices(G.pieces(), state), ctx, target))
    case +n T.All{left, right}:
      S.both(evaluate(~D, ~admit, n, left, ctx, target), unit => evaluate(~D, ~admit, n, right, ctx, target))
    case +n T.Any{left, right}:
      S.either(evaluate(~D, ~admit, n, left, ctx, target), unit => evaluate(~D, ~admit, n, right, ctx, target))

def returns(~D: Data, ~admit: D -> G.State -> Bool, steps: Nat, ctx: D, target: +List<G.State>, start: G.State) -> Bool:
  evaluate(~D, ~admit, steps, T.Follow{start}, ctx, target)

def filter(~D: Data, ~admit: D -> G.State -> Bool, +steps: Nat, +ctx: D, +target: +List<G.State>,
  sources: +List<G.State>) -> +List<G.State>:
  match sources:
    case Nil{}: []
    case Con{+state, rest}:
      List.filter.put(G.State, state, filter(~D, ~admit, steps, ctx, target, rest),
        returns(~D, ~admit, steps, ctx, target, state))

def shrink(~D: Data, ~admit: D -> G.State -> Bool, +period: Nat, +ctx: D,
  +current: +List<G.State>) -> +List<G.State>:
  filter(~D, ~admit, period, ctx, current, current)

def length(states: +List<G.State>) -> Nat:
  List.length(&2, G.State, states)

type Search is Data:
  Stable{states: +List<G.State>}
  Pending{states: +List<G.State>}

def advance(+current: +List<G.State>, next: +List<G.State>, stable: Bool, more: +List<G.State> -> Search) -> Search:
  match stable:
    case True{}: Stable{current}
    case False{}: more(next)

def iterate(~D: Data, ~admit: D -> G.State -> Bool, fuel: Nat, +period: Nat, +ctx: D, +current: +List<G.State>) -> Search:
  match fuel:
    case 0n: Pending{current}
    case 1n+rest:
      +next = shrink(~D, ~admit, period, ctx, current)
      advance(current, next, Nat.is_eq(length(current), length(next)),
        states => iterate(~D, ~admit, rest, period, ctx, states))

def solve(~D: Data, ~admit: D -> G.State -> Bool, +period: Nat, +ctx: D, +catalog: +List<G.State>) -> Search:
  iterate(~D, ~admit, 1n+length(catalog), period, ctx, catalog)

def solve_35(~D: Data, ~admit: D -> G.State -> Bool, +ctx: D, +catalog: +List<G.State>) -> Search:
  solve(~D, ~admit, 35n, ctx, catalog)

def states(result: Search) -> +List<G.State>:
  match result:
    case Stable{values}: values
    case Pending{values}: values
