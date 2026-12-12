# 18. A reachable failure of the seven-draw extension test
import Base
import ../Tetris/Game.bend as G
import ../Tetris/OpeningBoundary.bend as O
import ../Tetris/StrategyTable.bend as T
import ../Proofs/FirstLossTable.bend as L
import ../Proofs/FirstLossWords.bend as W
import ../Proofs/FirstLossExcursion.bend as X
import ../Proofs/FirstLossEmptyExcursion.bend as Start
import ../Proofs/FirstLossExcursionZeros.bend as Z
import ../Proofs/FirstLossExcursionCutoff.bend as Cut
import ../Proofs/ChainLink1Table.bend as Rows
import ../Proofs/FirstLossExcursionBound.bend as Bound
import ./SecondBagWindow.bend as Window
import ./SecondBagLoss.bend as Lose

def endpoint(side: Bool) -> G.State:
  match side:
    case True{}: O.t_first()
    case False{}: O.z_first()

def full_window(+side: Bool,+i: Nat,+within: {Nat.is_lt(i,7n) == True{} : Bool}) ->
  {W.mass(~T.Table,~L.choose,Rows.table1(),i,G.pieces(),endpoint(side)) == 0n : Nat}:
  match side:
    case True{}: Pair.fst({W.mass(~T.Table,~L.choose,Rows.table1(),i,G.pieces(),O.t_first()) == 0n : Nat},
      {W.mass(~T.Table,~L.choose,Rows.table1(),i,G.pieces(),O.z_first()) == 0n : Nat},Window.first_loss_second_bag_window(i,within))
    case False{}: Pair.snd({W.mass(~T.Table,~L.choose,Rows.table1(),i,G.pieces(),O.t_first()) == 0n : Nat},
      {W.mass(~T.Table,~L.choose,Rows.table1(),i,G.pieces(),O.z_first()) == 0n : Nat},Window.first_loss_second_bag_window(i,within))

def losing(side: Bool) -> {X.excursion(~T.Table,~L.choose,~Start.hit,Rows.table1(),Lose.word(),endpoint(side)) == False{} : Bool}:
  match side:
    case True{}: Pair.fst({X.excursion(~T.Table,~L.choose,~Start.hit,Rows.table1(),Lose.word(),O.t_first()) == False{} : Bool},
      {X.excursion(~T.Table,~L.choose,~Start.hit,Rows.table1(),Lose.word(),O.z_first()) == False{} : Bool},Lose.first_loss_repeated_table_excursion())
    case False{}: Pair.snd({X.excursion(~T.Table,~L.choose,~Start.hit,Rows.table1(),Lose.word(),O.t_first()) == False{} : Bool},
      {X.excursion(~T.Table,~L.choose,~Start.hit,Rows.table1(),Lose.word(),O.z_first()) == False{} : Bool},Lose.first_loss_repeated_table_excursion())

# Guarantees: for either opening endpoint, some state on a pre-return
# path has seven zero first-excursion coefficients followed by a positive
# eighth. This refutes the width-seven extension for this fixed table.
law first_loss_second_bag_seven_gap:
  for +side: Bool
  Cut.Gap(~T.Table,~L.choose,~Start.hit,Rows.table1(),endpoint(side),7n)
def first_loss_second_bag_seven_gap(side):
  Lose.first_loss_second_bag_cutoff_gap(Rows.table1(),endpoint(side),7n,+i => +within =>
    Z.first_loss_zero_before_return(~T.Table,~L.choose,~Start.hit,Rows.table1(),endpoint(side),i,full_window(side,i,within)),losing(side))

# Guarantees: no choice of nonnegative, state-dependent weights gives the
# repeated second-bag table a width-seven bound from either opening board.
law first_loss_second_bag_rejects_weights:
  for ~weights: G.State -> Nat -> Nat
  for +side: Bool
  for proposed: Bound.Bound(~T.Table,~L.choose,~Start.hit,~weights,Rows.table1(),endpoint(side),7n)
  Empty
def first_loss_second_bag_rejects_weights(weights,side,proposed):
  Cut.exclude(~T.Table,~L.choose,~Start.hit,Rows.table1(),endpoint(side),7n,first_loss_second_bag_seven_gap(side),
    Bound.first_loss_excursion_bound_extends(~T.Table,~L.choose,~Start.hit,~weights,Rows.table1(),endpoint(side),7n,proposed))
