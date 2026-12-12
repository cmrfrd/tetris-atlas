# 18. A one-sided recurrence before the first return
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ./FirstLossWords.bend as W
import ./FirstLossExcursionMass.bend as M
import ./Arithmetic.bend as A
import ./FullClear.bend as Clear
import ./Clearing.bend as Sum
import ./FirstLossCutoff.bend as Cut
import ./FirstLossExcursionZeros.bend as Z
import ./FirstLossExcursionCutoff.bend as X
import ./FirstLossEmptyExcursion.bend as Start
import ./ReturnBranches.bend as Root

def earlier(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool, ~w: G.State -> Nat -> Nat,
  +ctx: D, +x: G.State, size: Nat) -> Nat:
  match size:
    case 0n: 0n
    case 1n++k: Nat.add(Nat.mul(Z.pre(~D,~choose,~hit,ctx,k,G.pieces(),x),w(x,k)),earlier(~D,~choose,~hit,~w,ctx,x,k))

# Inspect the last count before spending the window proof. A positive
# count contradicts it. A zero leaves the shorter window to check.
def drop_last(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool, ~w: G.State -> Nat -> Nat,
  +ctx: D, +x: G.State, +k: Nat, which: Either<&2,&2,X.Zero(~D,~choose,~hit,ctx,x,k),X.Late(~D,~choose,~hit,ctx,k,x)>,
  window: X.InitialZeros(~D,~choose,~hit,ctx,x,1n+k),
  prior: X.InitialZeros(~D,~choose,~hit,ctx,x,k) -> {earlier(~D,~choose,~hit,~w,ctx,x,k) == 0n : Nat}) ->
  {earlier(~D,~choose,~hit,~w,ctx,x,1n+k) == 0n : Nat}:
  match which:
    case Inl{zero}:
      %Equal.sym(Nat,Z.pre(~D,~choose,~hit,ctx,k,G.pieces(),x),0n,zero) :
        {Nat.add(Nat.mul(_,w(x,k)),earlier(~D,~choose,~hit,~w,ctx,x,k)) == 0n : Nat}
      prior(+i => lt => window(i,A.le_lt(i,k,A.le_trans(i,1n+i,k,A.le_step(i,i,A.le_refl(i)),A.lt_succ_le(i,k,lt)))))
    case Inr{positive}:
      +v = Z.pre(~D,~choose,~hit,ctx,k,G.pieces(),x)
      Empty.absurd({earlier(~D,~choose,~hit,~w,ctx,x,1n+k) == 0n : Nat},A.false_true(
        %positive : {_ == True{} : Bool}
        Equal.cong(Nat,Bool,j => Nat.is_eq(0n,j),v,0n,window(k,A.le_lt(k,k,A.le_refl(k))))))

def earlier_zero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool, ~w: G.State -> Nat -> Nat,
  +ctx: D, +x: G.State, +d: Nat, window: X.InitialZeros(~D,~choose,~hit,ctx,x,d)) ->
  {earlier(~D,~choose,~hit,~w,ctx,x,d) == 0n : Nat}:
  match d:
    case 0n: {==}
    case 1n++k: drop_last(~D,~choose,~hit,~w,ctx,x,k,Cut.decide(Z.pre(~D,~choose,~hit,ctx,k,G.pieces(),x)),window,
      short => earlier_zero(~D,~choose,~hit,~w,ctx,x,k,short))

# Offset i counts first losses on reveal i+1 without an earlier hit.
# The d weights may depend on the state. They do not affect moves.
def Bound(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool, ~weights: G.State -> Nat -> Nat,
  +ctx: D, +start: G.State, +d: Nat) -> Type:
  @+rev: +List<G.Piece> -> @+x: G.State -> X.Path(~D,~choose,~hit,ctx,start,rev,x) ->
    {Nat.is_le(Z.pre(~D,~choose,~hit,ctx,d,G.pieces(),x),
      earlier(~D,~choose,~hit,~weights,ctx,x,d)) == True{} : Bool}

# Guarantees: an upper bound by earlier coefficients extends every
# reachable zero window, even when some weights vanish or d is zero.
law first_loss_excursion_bound_extends:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~hit: G.State -> Bool
  for ~weights: G.State -> Nat -> Nat
  for +ctx: D
  for +start: G.State
  for +d: Nat
  for bound: Bound(~D,~choose,~hit,~weights,ctx,start,d)
  X.Extends(~D,~choose,~hit,ctx,start,d)
def first_loss_excursion_bound_extends(D,choose,hit,weights,ctx,start,d,bound):
  +rev => +x => path => window =>
    +last = Z.pre(~D,~choose,~hit,ctx,d,G.pieces(),x)
    Clear.le_zero(last,A.le_right(last,earlier(~D,~choose,~hit,~weights,ctx,x,d),0n,
      earlier_zero(~D,~choose,~hit,~weights,ctx,x,d,window),bound(rev,x,path)))

# Guarantees: the same inequality up to the first empty refill and d
# initial zero counts suffice for infinite play by a single online policy.
law first_loss_empty_excursion_bound_play:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~weights: G.State -> Nat -> Nat
  for +ctx: D
  for +d: Nat
  for early: X.InitialZeros(~D,~choose,~Start.hit,ctx,G.init(),d)
  for bound: Bound(~D,~choose,~Start.hit,~weights,ctx,G.init(),d)
  Root.InfinitePlay()
def first_loss_empty_excursion_bound_play(D,choose,weights,ctx,d,early,bound):
  X.first_loss_empty_excursion_cutoff(~D,~choose,ctx,d,early,
    first_loss_excursion_bound_extends(~D,~choose,~Start.hit,~weights,ctx,G.init(),d,bound))

# Each of the seven reveals contributes at most one suffix tree.
# Missing draws, earlier failures and returns can only reduce the count.
def branch_cap(+fail: Nat,f: G.State -> Nat,+out: Maybe<&2,G.Outcome>,+cap: Nat,
  stop: {Nat.is_le(fail,cap) == True{} : Bool},play: @+y: G.State -> {Nat.is_le(f(y),cap) == True{} : Bool}) ->
  {Nat.is_le(W.branch(fail,f,out),cap) == True{} : Bool}:
  match out:
    case None{}: A.zero_le(cap)
    case Some{G.Invalid{}}: stop
    case Some{G.TopOut{}}: stop
    case Some{G.Played{+y,lines}}: play(y)

def mass_cap(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,+ctx: D,+n: Nat,+ps: +List<G.Piece>,+x: G.State) ->
  {Nat.is_le(W.mass(~D,~choose,ctx,n,ps,x),Nat.mul(List.length(&2,G.Piece,ps),Nat.pow(7n,n))) == True{} : Bool}:
  match n ps:
    case _ Nil{}: {==}
    case 0n Con{+p,+rest}:
      +out = V.step(~D,~choose,ctx,G.draw(x,p))
      A.add_bounds(W.branch(1n,y => 0n,out),1n,W.mass(~D,~choose,ctx,0n,rest,x),Nat.mul(List.length(&2,G.Piece,rest),1n),
        branch_cap(1n,y => 0n,out,1n,{==},+y => {==}),mass_cap(~D,~choose,ctx,0n,rest,x))
    case 1n++k Con{+p,+rest}:
      +out = V.step(~D,~choose,ctx,G.draw(x,p))
      +cap = Nat.pow(7n,1n+k)
      A.add_bounds(W.branch(0n,y => W.mass(~D,~choose,ctx,k,G.pieces(),y),out),cap,
        W.mass(~D,~choose,ctx,1n+k,rest,x),Nat.mul(List.length(&2,G.Piece,rest),cap),
        branch_cap(0n,y => W.mass(~D,~choose,ctx,k,G.pieces(),y),out,cap,A.zero_le(cap),
          +y => mass_cap(~D,~choose,ctx,k,G.pieces(),y)),mass_cap(~D,~choose,ctx,1n+k,rest,x))

# Guarantees: the before-return count on draw d+1 never exceeds the
# number of length-(d+1) words over the full seven-piece alphabet.
law first_loss_excursion_word_bound:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~hit: G.State -> Bool
  for +ctx: D
  for +x: G.State
  for +d: Nat
  {Nat.is_le(Z.pre(~D,~choose,~hit,ctx,d,G.pieces(),x),Nat.pow(7n,1n+d)) == True{} : Bool}
def first_loss_excursion_word_bound(D,choose,hit,ctx,x,d):
  +a = Z.pre(~D,~choose,~hit,ctx,d,G.pieces(),x)
  +b = M.count(~D,~choose,~hit,ctx,M.AfterReturn{},d,G.pieces(),x)
  +cap = Nat.pow(7n,1n+d)
  A.le_trans(a,Nat.add(a,b),cap,Sum.le_add(a,b),A.le_left(W.mass(~D,~choose,ctx,d,G.pieces(),x),Nat.add(a,b),cap,
    M.first_loss_excursion_mass(~D,~choose,~hit,ctx,d,G.pieces(),x),mass_cap(~D,~choose,ctx,d,G.pieces(),x)))

# A positive earlier count contributes at least one whole multiplier.
# Thus any upper bound on the newest count suffices as a weight.
def cover(+v: Nat,+last: Nat,+cap: Nat,+tail: Nat,bound: {Nat.is_le(last,cap) == True{} : Bool},
  skip: {v == 0n : Nat} -> {Nat.is_le(last,tail) == True{} : Bool}) ->
  {Nat.is_le(last,Nat.add(Nat.mul(v,cap),tail)) == True{} : Bool}:
  match v:
    case 0n: skip({==})
    case 1n++n: A.le_trans(last,Nat.mul(1n+n,cap),Nat.add(Nat.mul(1n+n,cap),tail),
      A.le_trans(last,cap,Nat.mul(1n+n,cap),bound,Sum.le_add(cap,Nat.mul(n,cap))),Sum.le_add(Nat.mul(1n+n,cap),tail))

def cover_window(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,~cap: G.State -> Nat,
  +ctx: D,+d: Nat,+x: G.State,+size: Nat,+bound: {Nat.is_le(Z.pre(~D,~choose,~hit,ctx,d,G.pieces(),x),cap(x)) == True{} : Bool},
  extend: X.InitialZeros(~D,~choose,~hit,ctx,x,size) -> X.Zero(~D,~choose,~hit,ctx,x,d)) ->
  {Nat.is_le(Z.pre(~D,~choose,~hit,ctx,d,G.pieces(),x),earlier(~D,~choose,~hit,~(y => i => cap(y)),ctx,x,size)) == True{} : Bool}:
  match size:
    case 0n:
      +last = Z.pre(~D,~choose,~hit,ctx,d,G.pieces(),x)
      A.le_left(0n,last,0n,Equal.sym(Nat,last,0n,extend(+i => lt => Empty.absurd(X.Zero(~D,~choose,~hit,ctx,x,i),
        A.succ_ne_zero(i,Clear.le_zero(1n+i,A.lt_succ_le(i,0n,lt)))))),{==})
    case 1n++k:
      cover(Z.pre(~D,~choose,~hit,ctx,k,G.pieces(),x),Z.pre(~D,~choose,~hit,ctx,d,G.pieces(),x),cap(x),
        earlier(~D,~choose,~hit,~(y => i => cap(y)),ctx,x,k),bound,
        zero => cover_window(~D,~choose,~hit,~cap,ctx,d,x,k,bound,short => extend(+i => lt =>
          X.through(~D,~choose,~hit,ctx,x,k,short,zero,i,A.lt_succ_le(i,1n+k,lt),A.cut(i,k)))))

# Guarantees: local extension alone supplies a concrete bound, without
# assuming initial zeros. All d weights at x equal its draw d+1 count.
law first_loss_excursion_extension_bound:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~hit: G.State -> Bool
  for ~ctx: D
  for ~d: Nat
  for +start: G.State
  for extend: X.Extends(~D,~choose,~hit,ctx,start,d)
  Bound(~D,~choose,~hit,~(y => i => Z.pre(~D,~choose,~hit,ctx,d,G.pieces(),y)),ctx,start,d)
def first_loss_excursion_extension_bound(D,choose,hit,ctx,d,start,extend):
  +rev => +x => path => cover_window(~D,~choose,~hit,~(y => Z.pre(~D,~choose,~hit,ctx,d,G.pieces(),y)),ctx,d,x,d,
    A.le_refl(Z.pre(~D,~choose,~hit,ctx,d,G.pieces(),x)),extend(rev,x,path))

# Guarantees: one constant multiplier works for every state and every
# earlier offset. It depends only on d, even when the bag phase varies.
law first_loss_excursion_uniform_bound:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~hit: G.State -> Bool
  for ~d: Nat
  for +ctx: D
  for +start: G.State
  for extend: X.Extends(~D,~choose,~hit,ctx,start,d)
  Bound(~D,~choose,~hit,~(y => i => Nat.pow(7n,1n+d)),ctx,start,d)
def first_loss_excursion_uniform_bound(D,choose,hit,d,ctx,start,extend):
  +rev => +x => path => cover_window(~D,~choose,~hit,~(y => Nat.pow(7n,1n+d)),ctx,d,x,d,
    first_loss_excursion_word_bound(~D,~choose,~hit,ctx,x,d),extend(rev,x,path))
