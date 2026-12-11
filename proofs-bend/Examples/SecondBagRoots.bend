# 18. First-loss coefficients across the opening bag
import Base
import ../Tetris/Game.bend as G
import ../Tetris/StrategyTable.bend as T
import ../Tetris/OpeningBoundary.bend as O
import ../Proofs/FirstLossTable.bend as Loss
import ../Proofs/FirstLossWords.bend as W
import ../Proofs/StrategyTable.bend as Table
import ../Proofs/ChainLink1Table.bend as Data1

# A legal table row at a depth-matched start supplies the winning interval
# for the same table read as a deterministic policy by the first-loss runner.
def window_at(~table: T.Table, ~mem: G.Board -> Bool, +x: G.State, +n: Nat,
  +checked: {T.check(~mem,table) == True{} : Bool}, found: {T.has(table,x) == True{} : Bool},
  owes: {T.owed(T.key(x)) == 1n+n : Nat}, +i: Nat, within: {Nat.is_lt(i,1n+n) == True{} : Bool}) ->
  {W.mass(~T.Table,~Loss.choose,table,i,G.pieces(),x) == 0n : Nat}:
  Loss.first_loss_table_window(~table,~mem,n,x,Table.table_wins(~table,~mem,checked,1n+n,x,found,owes),i,within)

# Guarantees: both actual exhausted-bag endpoints are listed in the second
# table and owe seven draws. These equations inspect the literal trie.
law first_loss_second_bag_roots:
  {T.has(Data1.table1(),O.t_first()) == True{} : Bool} & {T.owed(T.key(O.t_first())) == 7n : Nat} &
  {T.has(Data1.table1(),O.z_first()) == True{} : Bool} & {T.owed(T.key(O.z_first())) == 7n : Nat}
def first_loss_second_bag_roots():
  ({==},{==},{==},{==})

# Guarantees: the table check and the two root lookups suffice for both
# first-loss windows. The table and target stay symbolic during this proof.
law first_loss_second_bag_from_rows:
  for ~table: T.Table
  for ~mem: G.Board -> Bool
  for +yes: {T.check(~mem,table) == True{} : Bool}
  for t: {T.has(table,O.t_first()) == True{} : Bool}
  for t_owed: {T.owed(T.key(O.t_first())) == 7n : Nat}
  for z: {T.has(table,O.z_first()) == True{} : Bool}
  for z_owed: {T.owed(T.key(O.z_first())) == 7n : Nat}
  for +i: Nat
  for +within: {Nat.is_lt(i,7n) == True{} : Bool}
  {W.mass(~T.Table,~Loss.choose,table,i,G.pieces(),O.t_first()) == 0n : Nat} &
  {W.mass(~T.Table,~Loss.choose,table,i,G.pieces(),O.z_first()) == 0n : Nat}
def first_loss_second_bag_from_rows(table,mem,yes,t,t_owed,z,z_owed,i,within):
  (window_at(~table,~mem,O.t_first(),6n,yes,t,t_owed,i,within),
   window_at(~table,~mem,O.z_first(),6n,yes,z,z_owed,i,within))
