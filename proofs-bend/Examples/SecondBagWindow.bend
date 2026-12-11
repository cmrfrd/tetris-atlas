# 18. First-loss coefficients across the opening bag
import Base
import ../Tetris/Game.bend as G
import ../Proofs/ChainLink1Check.bend as Checks
import ./SecondBagRoots.bend as Roots
import ../Tetris/StrategyTable.bend as T
import ../Tetris/OpeningBoundary.bend as O
import ../Proofs/FirstLossTable.bend as Loss
import ../Proofs/FirstLossWords.bend as W
import ../Proofs/ChainLink1Table.bend as Data1

def checked_at(~table: T.Table, same: {Data1.table1() == table : T.Table},
  checked: {T.check(~Checks.target,Data1.table1()) == True{} : Bool}) -> {T.check(~Checks.target,table) == True{} : Bool}:
  %same : {T.check(~Checks.target,_) == True{} : Bool}
  checked

# Unpack the checked literal lookups before plugging in the table template.
def with_roots(~table: T.Table, ~mem: G.Board -> Bool, +yes: {T.check(~mem,table) == True{} : Bool},
  roots: {T.has(table,O.t_first()) == True{} : Bool} & {T.owed(T.key(O.t_first())) == 7n : Nat} &
    {T.has(table,O.z_first()) == True{} : Bool} & {T.owed(T.key(O.z_first())) == 7n : Nat},
  +i: Nat,+within: {Nat.is_lt(i,7n) == True{} : Bool}) ->
  {W.mass(~T.Table,~Loss.choose,table,i,G.pieces(),O.t_first()) == 0n : Nat} &
  {W.mass(~T.Table,~Loss.choose,table,i,G.pieces(),O.z_first()) == 0n : Nat}:
  (t,nt,z,nz) = roots
  Roots.first_loss_second_bag_from_rows(~table,~mem,yes,t,nt,z,nz,i,within)

# Guarantees: one visible-turn table policy has no first loss on any draw
# of the second bag, starting from either exact endpoint of the opening.
law first_loss_second_bag_window:
  for +i: Nat
  for +within: {Nat.is_lt(i,7n) == True{} : Bool}
  {W.mass(~T.Table,~Loss.choose,Data1.table1(),i,G.pieces(),O.t_first()) == 0n : Nat} &
  {W.mass(~T.Table,~Loss.choose,Data1.table1(),i,G.pieces(),O.z_first()) == 0n : Nat}
def first_loss_second_bag_window(i,within):
  with_roots(~Data1.table1(),~Checks.target,checked_at(~Data1.table1(),{==},Checks.checked()),
    Roots.first_loss_second_bag_roots(),i,within)
