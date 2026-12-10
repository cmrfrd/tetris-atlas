# Small exact controls for first passage, order multiplicity and bag indexing.
import Base
import ../Proofs/BagLossSeries.bend as B
import ../Proofs/FirstLossSeries.bend as S
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R

# Guarantees: both O/I orders fail on the stacked board. From empty, both orders survive to mask zero and each contributes its endpoint weight.
law bag_loss_examples:
  {B.weighted_losses(~Unit,~S.example_move,2n,0n,Unit{},S.two_piece_stack()) == 2n : Nat} &
  {S.bag_order_sum(~Unit,~S.example_move,~(c => y => Bool.pick(Nat,U32.is_zero(R.state_bag(y)),3n,0n)),2n,1n,Unit{},G.State{G.empty(),3}) == 6n : Nat} &
  {B.bag_loss(~Unit,~S.outside_board,0n,Unit{},G.init()) == 5040n : Nat} &
  {B.bag_loss(~Unit,~S.outside_board,1n,Unit{},G.init()) == 0n : Nat} &
  {B.boundary_loss(~Unit,~S.outside_board,7n,1n,Unit{},G.init()) == 0n : Nat}
def bag_loss_examples():
  ({==},{==},{==},{==},{==})
