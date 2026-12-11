# Small exact controls for first passage, order multiplicity and bag indexing.
import Base
import ../Proofs/BagLossSeries.bend as B
import ../Proofs/FirstLossCheckpoint.bend as Checkpoint
import ../Proofs/FirstLossSeries.bend as S
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ../Tetris/Policy.bend as P

# Guarantees: both O/I orders fail on the stacked board. From empty, both orders survive to mask zero and each contributes its endpoint weight.
law bag_loss_examples:
  {B.weighted_losses(~Unit,~S.example_move,2n,0n,Unit{},S.two_piece_stack()) == 2n : Nat} &
  {S.bag_order_sum(~Unit,~S.example_move,~(c => y => Bool.pick(Nat,U32.is_zero(R.state_bag(y)),3n,0n)),2n,1n,Unit{},G.State{G.empty(),3}) == 6n : Nat} &
  {B.bag_loss(~Unit,~S.outside_board,0n,Unit{},G.init()) == 5040n : Nat} &
  {B.bag_loss(~Unit,~S.outside_board,1n,Unit{},G.init()) == 0n : Nat} &
  {B.boundary_loss(~Unit,~S.outside_board,7n,1n,Unit{},G.init()) == 0n : Nat}
def bag_loss_examples():
  ({==},{==},{==},{==},{==})

# Exactly O,I,S,Z,T,L,J can survive the first bag. The O opening requires an
# empty left column. That column is occupied after the first bag, so even the
# matching O opening fails on the first draw after refill. Rejected turns
# deliberately use an invalid column to give a simple exact counting control.
def permitted(+remaining: U32, board: G.Board) -> Bool:
  G.Board{first,b,c,d,e,f,g,h,i,j} = board
  Bool.or(Bool.and(U32.is_eq(remaining,126),U32.is_zero(first)),
    Bool.or(U32.is_eq(remaining,124),Bool.or(U32.is_eq(remaining,120),
    Bool.or(U32.is_eq(remaining,112),Bool.or(U32.is_eq(remaining,96),
    Bool.or(U32.is_eq(remaining,64),U32.is_zero(remaining)))))))

def single_order(ctx: Unit, turn: G.Turn) -> P.AtlasMove:
  G.Turn{board,remaining,piece} = turn
  P.AtlasMove{G.R0{},Bool.pick(Nat,permitted(remaining,board),0n,G.cols())}

# Guarantees: 5,039 orders first fail in bag one. Each of the seven next reveals first fails after the surviving order, accounting for 5,040 complete second bags.
law bag_loss_after_refill:
  {B.boundary_loss(~Unit,~single_order,7n,0n,Unit{},G.init()) == 5039n : Nat} &
  {S.loss_count(~Unit,~single_order,7n,Unit{},G.init()) == 7n : Nat} &
  {B.boundary_loss(~Unit,~single_order,7n,1n,Unit{},G.init()) == 5040n : Nat}
def bag_loss_after_refill():
  ({==},{==},{==})

# Guarantees: cutting after the first seven placements counts all seven losing next reveals from the one order that survives to refill.
law bag_loss_checkpoint_refill:
  {Checkpoint.checkpoint_count(~Unit,~single_order,Unit{},7n,0n,G.pieces(),G.init()) == 7n : Nat}
def bag_loss_checkpoint_refill():
  Equal.trans(Nat,Checkpoint.checkpoint_count(~Unit,~single_order,Unit{},7n,0n,G.pieces(),G.init()),
    S.loss_count(~Unit,~single_order,7n,Unit{},G.init()),7n,
    Checkpoint.first_loss_at_checkpoint(~Unit,~single_order,Unit{},7n,0n,G.pieces(),G.init()),{==})
