import Base
import ../Tetris/Game.bend as G
import ../Tetris/History.bend as H
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C
import ../Tetris/FiveBag.bend as F

law canonical_return:
  H.GameHistory(F.canonical_records(), G.init(), G.State{G.empty(), 0}) &
  {H.plays(F.canonical_records()) == 35n : Nat} & {H.cleared(F.canonical_records()) == 14n : Nat}
def canonical_return():
  (({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, {==}))))))))))))))))))))))))))))))))))), {==}, {==})

law reverse_return:
  H.GameHistory(F.reverse_records(), G.init(), G.State{G.empty(), 0}) &
  {H.plays(F.reverse_records()) == 35n : Nat} & {H.cleared(F.reverse_records()) == 14n : Nat}
def reverse_return():
  (({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, {==}))))))))))))))))))))))))))))))))))), {==}, {==})


law trace_family_not_controllable:
  {C.cpre(F.trace_nodes(), G.init()) == False{} : Bool}
def trace_family_not_controllable():
  {==}

law trace_policy_not_closed:
  {P.closed_check(F.trace_policy(), F.trace_nodes()) == False{} : Bool}
def trace_policy_not_closed():
  {==}
