# 18. First-loss coefficients across a checkpoint
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ./Arithmetic.bend as A
import ./FirstLossWords.bend as W

# Follow d successful placements, then count first losses on continuation
# draw j+1. Start with G.pieces(). Recursion over the list sums distinct
# reveal orders even when they reach the same state. Each successor uses
# its own board and bag, including automatic refill on the next draw.
def checkpoint_count(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D,
  +d: Nat, +j: Nat, pieces: +List<G.Piece>, +x: G.State) -> Nat:
  match d pieces:
    case 0n +ps: W.mass(~D,~choose,ctx,j,ps,x)
    case 1n+n Nil{}: 0n
    case 1n++n Con{+p,+rest}:
      Nat.add(W.branch(0n,y => checkpoint_count(~D,~choose,ctx,n,j,G.pieces(),y),V.step(~D,~choose,ctx,G.draw(x,p))),
        checkpoint_count(~D,~choose,ctx,1n+n,j,rest,x))

def step_equal(+out: Maybe<&2,G.Outcome>, f: G.State -> Nat, g: G.State -> Nat,
  each: @+y: G.State -> {f(y) == g(y) : Nat}) -> {W.branch(0n,f,out) == W.branch(0n,g,out) : Nat}:
  match out:
    case Some{G.Played{+y,lines}}: each(y)
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}

# Guarantees: the first-loss count on draw d+j+1 is the sum, over surviving length-d prefixes, of the first-loss counts on continuation draw j+1.
law first_loss_at_checkpoint:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +d: Nat
  for +j: Nat
  for +pieces: +List<G.Piece>
  for +x: G.State
  {checkpoint_count(~D,~choose,ctx,d,j,pieces,x) ==
    W.mass(~D,~choose,ctx,Nat.add(d,j),pieces,x) : Nat}
def first_loss_at_checkpoint(D,choose,ctx,d,j,pieces,x):
  match d pieces:
    case 0n ps: {==}
    case 1n+n Nil{}: {==}
    case 1n++n Con{+p,+rest}:
      +out = V.step(~D,~choose,ctx,G.draw(x,p))
      A.add_equal(W.branch(0n,y => checkpoint_count(~D,~choose,ctx,n,j,G.pieces(),y),out),
        W.branch(0n,y => W.mass(~D,~choose,ctx,Nat.add(n,j),G.pieces(),y),out),
        checkpoint_count(~D,~choose,ctx,1n+n,j,rest,x),W.mass(~D,~choose,ctx,1n+Nat.add(n,j),rest,x),
        step_equal(out,y => checkpoint_count(~D,~choose,ctx,n,j,G.pieces(),y),
          y => W.mass(~D,~choose,ctx,Nat.add(n,j),G.pieces(),y),
          y => first_loss_at_checkpoint(~D,~choose,ctx,n,j,G.pieces(),y)),
        first_loss_at_checkpoint(~D,~choose,ctx,1n+n,j,rest,x))
