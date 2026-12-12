# 18. Renewal at the empty-board refill
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ../Tetris/Equality.bend as E
import ./FirstLossExcursionMass.bend as M
import ./FirstLossEmptyExcursion.bend as Start
import ./FirstReturnConvolution.bend as R
import ./FirstReturnWindow.bend as Win
import ./FirstLossWords.bend as W
import ./Arithmetic.bend as A

# The new game stores a full mask, while a completed bag stores zero.
# At either state the next reveal gives exactly the same turn. The
# distinction still matters when testing for a return after a placement.
def loss_fresh(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,+ctx: D,+n: Nat,+ps: +List<G.Piece>) ->
  {W.mass(~D,~choose,ctx,n,ps,Start.refill()) == W.mass(~D,~choose,ctx,n,ps,G.init()) : Nat}:
  match n ps:
    case _ Nil{}: {==}
    case 0n Con{+p,+rest}:
      Equal.cong(Nat,Nat,v => Nat.add(W.branch(1n,y => 0n,V.step(~D,~choose,ctx,G.draw(G.init(),p))),v),
        W.mass(~D,~choose,ctx,0n,rest,Start.refill()),W.mass(~D,~choose,ctx,0n,rest,G.init()),loss_fresh(~D,~choose,ctx,0n,rest))
    case 1n++k Con{+p,+rest}:
      Equal.cong(Nat,Nat,v => Nat.add(W.branch(0n,y => W.mass(~D,~choose,ctx,k,G.pieces(),y),V.step(~D,~choose,ctx,G.draw(G.init(),p))),v),
        W.mass(~D,~choose,ctx,1n+k,rest,Start.refill()),W.mass(~D,~choose,ctx,1n+k,rest,G.init()),loss_fresh(~D,~choose,ctx,1n+k,rest))

def fresh_losses(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,+ctx: D,n: Nat) ->
  {R.losses(~D,~choose,~Start.refill(),ctx,n) == R.losses(~D,~choose,~G.init(),ctx,n) : +List<Nat>}:
  match n:
    case 0n: {==}
    case 1n++k:
      %Equal.sym(Nat,R.loss(~D,~choose,~Start.refill(),ctx,k),R.loss(~D,~choose,~G.init(),ctx,k),
        loss_fresh(~D,~choose,ctx,k,G.pieces())) : {Con{_,R.losses(~D,~choose,~Start.refill(),ctx,k)} == R.losses(~D,~choose,~G.init(),ctx,1n+k) : +List<Nat>}
      Equal.cong(+List<Nat>,+List<Nat>,xs => Con{R.loss(~D,~choose,~G.init(),ctx,k),xs},
        R.losses(~D,~choose,~Start.refill(),ctx,k),R.losses(~D,~choose,~G.init(),ctx,k),fresh_losses(~D,~choose,ctx,k))

# Guarantees: F equals A plus R times F coefficient by coefficient for the
# actual new game. Return counts stop at empty and exhausted. Every loss
# factor on the right uses the very same new game as F on the left.
law first_loss_empty_renewal:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +n: Nat
  {W.mass(~D,~choose,ctx,n,G.pieces(),G.init()) ==
    Nat.add(M.count(~D,~choose,~(y => E.state_same(y,Start.refill())),ctx,M.BeforeReturn{},n,G.pieces(),G.init()),
      R.convolution(~D,~choose,~G.init(),ctx,n,R.counts(~D,~choose,~Start.refill(),ctx,n,[G.init()]))) : Nat}
def first_loss_empty_renewal(D,choose,ctx,n):
  +weights = R.counts(~D,~choose,~Start.refill(),ctx,n,[G.init()])
  +a = M.count(~D,~choose,~(y => E.state_same(y,Start.refill())),ctx,M.BeforeReturn{},n,G.pieces(),G.init())
  %fresh_losses(~D,~choose,ctx,n) : {W.mass(~D,~choose,ctx,n,G.pieces(),G.init()) == Nat.add(a,R.product(_,weights)) : Nat}
  R.first_loss_return_convolution(~D,~choose,~Start.refill(),ctx,G.init(),n)

# Guarantees: at the first possible loss horizon from the empty board, the
# unrestricted and before-return counts agree exactly, including their
# multiplicities. The hypothesis concerns only shorter new-game horizons.
law first_loss_empty_first_failure:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +n: Nat
  for short: Win.ZeroPrefix(~D,~choose,~G.init(),ctx,Win.Full{},n,G.init())
  {R.loss(~D,~choose,~G.init(),ctx,n) == M.count(~D,~choose,~(y => E.state_same(y,Start.refill())),ctx,M.BeforeReturn{},n,G.pieces(),G.init()) : Nat}
def first_loss_empty_first_failure(D,choose,ctx,n,short):
  +a = M.count(~D,~choose,~(y => E.state_same(y,Start.refill())),ctx,M.BeforeReturn{},n,G.pieces(),G.init())
  +weights = R.counts(~D,~choose,~Start.refill(),ctx,n,[G.init()])
  +product = R.convolution(~D,~choose,~G.init(),ctx,n,weights)
  A.omit_zero_term(R.loss(~D,~choose,~G.init(),ctx,n),a,product,
    first_loss_empty_renewal(~D,~choose,ctx,n),
    Win.product_zero(~D,~choose,~G.init(),ctx,n,weights,short))
