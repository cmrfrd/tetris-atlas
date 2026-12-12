# 18. Finite zero windows of the first-return series
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ./FirstLossWords.bend as W
import ./FirstLossExcursionMass.bend as M
import ./FirstReturnConvolution.bend as R
import ./Arithmetic.bend as A
import ../Tetris/Equality.bend as E

# A window stores the newest coefficient proof first. This gives access to
# each shorter horizon in the Cauchy product without comparing Nat indices.
type Series is Data:
  Full{}
  Before{}

def coefficient(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,
  +ctx: D,kind: Series,+n: Nat,+x: G.State) -> Nat:
  match kind:
    case Full{}: W.mass(~D,~choose,ctx,n,G.pieces(),x)
    case Before{}: M.count(~D,~choose,~(y => E.state_same(y,base)),ctx,M.BeforeReturn{},n,G.pieces(),x)

def ZeroPrefix(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,
  +ctx: D,+kind: Series,n: Nat,+x: G.State) -> Data:
  match n:
    case 0n: Unit
    case 1n++k: Sigma<&2,&2,{coefficient(~D,~choose,~base,ctx,kind,k,x) == 0n : Nat},_ => ZeroPrefix(~D,~choose,~base,ctx,kind,k,x)>

def scale_zero(r: Nat,+f: Nat,+zero: {f == 0n : Nat}) -> {Nat.mul(r,f) == 0n : Nat}:
  %Equal.sym(Nat,f,0n,zero) : {Nat.mul(r,_) == 0n : Nat}
  A.mul_zero(r)

def product_zero(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,+n: Nat,
  +weights: +List<Nat>,prior: ZeroPrefix(~D,~choose,~base,ctx,Full{},n,base)) ->
  {R.convolution(~D,~choose,~base,ctx,n,weights) == 0n : Nat}:
  match n weights:
    case 0n _: {==}
    case 1n+k Nil{}: {==}
    case 1n++k Con{+r,+rest}:
      (+last,earlier) = prior
      +f = R.loss(~D,~choose,~base,ctx,k)
      A.add_equal(Nat.mul(r,f),0n,R.convolution(~D,~choose,~base,ctx,k,rest),0n,
        scale_zero(r,f,last),product_zero(~D,~choose,~base,ctx,k,rest,earlier))

# Guarantees: if all shorter loss counts from the restart are zero, the
# count at the current draw equals the before-return count, even for a
# different initial state. At the first loss this is exact multiplicity.
law first_loss_agrees_until_failure:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~base: G.State
  for +ctx: D
  for +x: G.State
  for +n: Nat
  for prior: ZeroPrefix(~D,~choose,~base,ctx,Full{},n,base)
  {coefficient(~D,~choose,~base,ctx,Full{},n,x) == coefficient(~D,~choose,~base,ctx,Before{},n,x) : Nat}
def first_loss_agrees_until_failure(D,choose,base,ctx,x,n,prior):
  +a = coefficient(~D,~choose,~base,ctx,Before{},n,x)
  +weights = R.counts(~D,~choose,~base,ctx,n,[x])
  +product = R.convolution(~D,~choose,~base,ctx,n,weights)
  A.omit_zero_term(coefficient(~D,~choose,~base,ctx,Full{},n,x),a,product,
    R.first_loss_return_convolution(~D,~choose,~base,ctx,x,n),
    product_zero(~D,~choose,~base,ctx,n,weights,prior))

# Guarantees: at the restart state, every finite before-return zero
# window implies the unrestricted zero window at precisely the same width.
law first_loss_restore_window:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~base: G.State
  for +ctx: D
  for +n: Nat
  for before: ZeroPrefix(~D,~choose,~base,ctx,Before{},n,base)
  ZeroPrefix(~D,~choose,~base,ctx,Full{},n,base)
def first_loss_restore_window(D,choose,base,ctx,n,before):
  match n:
    case 0n: Unit{}
    case 1n++k:
      (last,rest) = before
      +earlier = first_loss_restore_window(~D,~choose,~base,ctx,k,rest)
      (Equal.trans(Nat,coefficient(~D,~choose,~base,ctx,Full{},k,base),coefficient(~D,~choose,~base,ctx,Before{},k,base),0n,
        first_loss_agrees_until_failure(~D,~choose,~base,ctx,base,k,earlier),last),earlier)

# Guarantees: conversely a full zero window gives the before-return
# zero window at the same width, including width zero.
law first_loss_restrict_window:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~base: G.State
  for +ctx: D
  for +n: Nat
  for full: ZeroPrefix(~D,~choose,~base,ctx,Full{},n,base)
  ZeroPrefix(~D,~choose,~base,ctx,Before{},n,base)
def first_loss_restrict_window(D,choose,base,ctx,n,full):
  match n:
    case 0n: Unit{}
    case 1n++k:
      (last,+earlier) = full
      (Equal.trans(Nat,coefficient(~D,~choose,~base,ctx,Before{},k,base),coefficient(~D,~choose,~base,ctx,Full{},k,base),0n,
        Equal.sym(Nat,coefficient(~D,~choose,~base,ctx,Full{},k,base),coefficient(~D,~choose,~base,ctx,Before{},k,base),
          first_loss_agrees_until_failure(~D,~choose,~base,ctx,base,k,earlier)),last),
        first_loss_restrict_window(~D,~choose,~base,ctx,k,earlier))
