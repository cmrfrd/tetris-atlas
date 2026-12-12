# 18. Recovering the full first-loss series from the initial excursion
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Equality.bend as E
import ./FirstLossExcursionMass.bend as M
import ./FirstLossEmptyExcursion.bend as Start
import ./FirstReturnConvolution.bend as R
import ./FirstReturnEmpty.bend as EmptyReturn

# A stage returns the before-return count at offset n and the return
# weights for draws 1 through n. Recovery reads only these two inputs.
type Stage is Data:
  Stage{before: Nat, weights: +List<Nat>}

def extend(stage: Stage,+previous: +List<Nat>) -> +List<Nat>:
  Stage{a,weights} = stage
  Con{Nat.add(a,R.product(previous,weights)),previous}

def recover(~D: Data,~stage: D -> Nat -> Stage,+ctx: D,size: Nat) -> +List<Nat>:
  match size:
    case 0n: []
    case 1n++n: extend(stage(ctx,n),recover(~D,~stage,ctx,n))

def excursion(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,+ctx: D,+n: Nat) -> Stage:
  Stage{M.count(~D,~choose,~(y => E.state_same(y,Start.refill())),ctx,M.BeforeReturn{},n,G.pieces(),G.init()),
    R.counts(~D,~choose,~Start.refill(),ctx,n,[G.init()])}

# Guarantees: every finite list of unrestricted first-loss counts can be
# computed from A and R alone, with a single pass over the draw lengths.
# This is a constructive coefficientwise inverse of the renewal equation.
law first_loss_recover_from_excursion:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +size: Nat
  {recover(~D,~(c => i => excursion(~D,~choose,c,i)),ctx,size) == R.losses(~D,~choose,~G.init(),ctx,size) : +List<Nat>}
def first_loss_recover_from_excursion(D,choose,ctx,size):
  match size:
    case 0n: {==}
    case 1n++n:
      +previous = R.losses(~D,~choose,~G.init(),ctx,n)
      +weights = R.counts(~D,~choose,~Start.refill(),ctx,n,[G.init()])
      +a = M.count(~D,~choose,~(y => E.state_same(y,Start.refill())),ctx,M.BeforeReturn{},n,G.pieces(),G.init())
      +f = R.loss(~D,~choose,~G.init(),ctx,n)
      +product = R.product(previous,weights)
      %Equal.sym(+List<Nat>,recover(~D,~(c => i => excursion(~D,~choose,c,i)),ctx,n),previous,
        first_loss_recover_from_excursion(~D,~choose,ctx,n)) : {extend(excursion(~D,~choose,ctx,n),_) == Con{f,previous} : +List<Nat>}
      Equal.cong(Nat,+List<Nat>,v => Con{v,previous},Nat.add(a,product),f,
        Equal.sym(Nat,f,Nat.add(a,product),EmptyReturn.first_loss_empty_renewal(~D,~choose,ctx,n)))
