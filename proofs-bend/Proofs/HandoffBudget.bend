import Base
import ../Tetris/Game.bend as G
import ../Tetris/History.bend as H
import ../Tetris/State.bend as State
import ../Tetris/Potential.bend as P
import ./HandoffBudgetLaws.bend as Laws
import ./PotentialHistory.bend as Potential
import ./Arithmetic.bend as A

def Laws.clean_bag_handoff_budget(start, end, records, valid, history, seven, clean):
  +before = P.value(State.state_board(start))
  +pieces = H.plays(records)
  A.le_right(before, Nat.mul(pieces, 4n), 28n,
    Equal.cong(Nat, Nat, n => Nat.mul(n, 4n), pieces, 7n, seven),
    Potential.solid_bound(records, start, end, valid, history, clean))

def subtract_bound(+a: Nat, +b: Nat, +c: Nat, bound: {Nat.is_le(a, Nat.add(b, c)) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(a, b), c) == True{} : Bool}:
  match a b:
    case _ 0n: bound
    case 0n 1n+p: A.zero_le(c)
    case 1n+q 1n+p: subtract_bound(q, p, c, bound)

def minus_bound(+before: Nat, +cost: Nat, +after: Nat, bound: {Nat.is_le(before, Nat.add(cost, after)) == True{} : Bool},
  eq: {cost == 28n : Nat}) -> {Nat.is_le(Nat.sub(before, 28n), after) == True{} : Bool}:
  +prior = Nat.is_le(Nat.sub(before, cost), after)
  +claim = Nat.is_le(Nat.sub(before, 28n), after)
  Equal.trans(Bool, claim, prior, True{},
    Equal.cong(Nat, Bool, value => Nat.is_le(Nat.sub(before, value), after), 28n, cost,
      Equal.sym(Nat, cost, 28n, eq)), subtract_bound(before, cost, after, bound))

def Laws.bag_handoff_retained_deficit(start, end, records, valid, history, seven):
  +before = P.value(State.state_board(start))
  +after = P.value(State.state_board(end))
  +cost = Nat.mul(H.plays(records), 4n)
  +same = Equal.cong(Nat, Nat, budget => Nat.mul(budget, 4n), H.plays(records), 7n, seven)
  +sum = Nat.add(after, cost)
  +alt = Nat.add(cost, after)
  +bound = Potential.bounded(records, start, end, valid, history)
  minus_bound(before, cost, after,
    A.le_right(before, sum, alt, A.add_comm(after, cost), bound), same)
