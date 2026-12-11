# 18. First-loss coefficients across a checked bag handoff
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/OpeningBoundary.bend as O
import ../Proofs/FirstLossOpening.bend as Opening
import ../Tetris/StrategyTable.bend as T
import ../Proofs/ChainLink1Table.bend as Row
import ../Proofs/FirstLossTable.bend as L
import ../Proofs/FirstLossWords.bend as W
import ../Proofs/FirstLossSafety.bend as Safety
import ../Proofs/FirstLossExcursion.bend as X
import ../Proofs/FirstLossEmptyExcursion.bend as Start
import ../Proofs/FirstLossExcursionCutoff.bend as Cut

# O I S Z T L J | O I S Z T L J | O I S. The prefix starts just after
# the opening and the table stays active through the later bag refills.
def tail() -> +List<G.Piece>:
  List.append(&2,G.Piece,[G.I{},G.S{},G.Z{},G.T{},G.L{},G.J{}],
    List.append(&2,G.Piece,G.pieces(),[G.O{},G.I{},G.S{}]))

def word() -> +List<G.Piece>:
  Con{G.O{},tail()}

# Guarantees: repeating the same second-bag policy first loses on its
# seventeenth draw from either endpoint, on this explicit legal word.
law first_loss_repeated_table_word:
  {W.first_fails(~T.Table,~L.choose,Row.table1(),word(),O.t_first()) == True{} : Bool} &
  {W.first_fails(~T.Table,~L.choose,Row.table1(),word(),O.z_first()) == True{} : Bool}
def first_loss_repeated_table_word():
  ({==},{==})

# Keep the horizon and policy data abstract while turning a word into a
# nonzero coefficient. This avoids expanding the entire loss tree when
# the kernel checks the concrete table.
def word_rules_out_zero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State,
  +p: G.Piece, +ps: +List<G.Piece>, +i: Nat, length: {List.length(&2,G.Piece,ps) == i : Nat},
  fails: {W.first_fails(~D,~choose,ctx,Con{p,ps},x) == True{} : Bool}) ->
  {W.mass(~D,~choose,ctx,i,G.pieces(),x) == 0n : Nat} -> Empty:
  %length : {W.mass(~D,~choose,ctx,_,G.pieces(),x) == 0n : Nat} -> Empty
  zero => Safety.first_loss_word_nonzero(~D,~choose,ctx,p,ps,x,fails,zero)

# Guarantees: for any table replaying this concrete word from an endpoint,
# a first failure on its final S rules out an all-zero first-loss tail.
law first_loss_second_bag_obstruction:
  for +table: T.Table
  for +x: G.State
  for fails: {W.first_fails(~T.Table,~L.choose,table,word(),x) == True{} : Bool}
  {W.mass(~T.Table,~L.choose,table,16n,G.pieces(),x) == 0n : Nat} -> Empty
def first_loss_second_bag_obstruction(table,x,fails):
  word_rules_out_zero(~T.Table,~L.choose,table,x,G.O{},tail(),16n,{==},fails)

# Guarantees: a positive coefficient at even one endpoint rules out a zero
# combined count. Keeping the count symbolic avoids expanding the tree.
law first_loss_second_bag_repeated_tail:
  for +table: T.Table
  for +x: G.State
  for +count: Nat
  for +other: Nat
  for split: Opening.iff_at(count,W.mass(~T.Table,~L.choose,table,16n,G.pieces(),x),other)
  for fails: {W.first_fails(~T.Table,~L.choose,table,word(),x) == True{} : Bool}
  {count == 0n : Nat} -> Empty
def first_loss_second_bag_repeated_tail(table,x,count,other,split,fails):
  zero => first_loss_second_bag_obstruction(table,x,fails,Pair.fst(
    {W.mass(~T.Table,~L.choose,table,16n,G.pieces(),x) == 0n : Nat},{other == 0n : Nat},
    Opening.from_zero(count,W.mass(~T.Table,~L.choose,table,16n,G.pieces(),x),other,split,zero)))

# Guarantees: the losing continuation from either opening board also loses
# before ever reaching empty at a refill. Stopping there cannot hide it.
law first_loss_repeated_table_excursion:
  {X.excursion(~T.Table,~L.choose,~Start.hit,Row.table1(),word(),O.t_first()) == False{} : Bool} &
  {X.excursion(~T.Table,~L.choose,~Start.hit,Row.table1(),word(),O.z_first()) == False{} : Bool}
def first_loss_repeated_table_excursion():
  ({==},{==})

# Guarantees: for every initial zero window certified at an endpoint where
# this word loses before returning, some state reached before the return
# violates the proposed next-zero implication. The witness includes its path.
law first_loss_second_bag_cutoff_gap:
  for +table: T.Table
  for +x: G.State
  for +d: Nat
  for early: Cut.InitialZeros(~T.Table,~L.choose,~Start.hit,table,x,d)
  for +bad: {X.excursion(~T.Table,~L.choose,~Start.hit,table,word(),x) == False{} : Bool}
  Cut.Gap(~T.Table,~L.choose,~Start.hit,table,x,d)
def first_loss_second_bag_cutoff_gap(table,x,d,early,bad):
  Cut.first_loss_excursion_cutoff_gap(~T.Table,~L.choose,~Start.hit,table,x,d,word(),[],x,{==},early,bad)
