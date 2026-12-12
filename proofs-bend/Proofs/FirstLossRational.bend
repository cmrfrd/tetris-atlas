import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/State.bend as R
import ../Tetris/Cells.bend as Cells
import ../Tetris/BagPrefixes.bend as Radix
import ./Arithmetic.bend as A
import ./FullClear.bend as Clear
import ./FirstLossWords.bend as W
import ./FirstLossCutoff.bend as Cut
import ./FirstLossSafety.bend as Safety
import ./ReturnBranches.bend as Root

# Multiplying a probability at draw i+1 by the common denominator at
# draw d+1 extends each first-failing prefix by the number of legal suffixes.
# The suffix count includes every refill and depends only on the bag phase.
def scaled(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +d: Nat, +i: Nat) -> Nat:
  Nat.mul(W.mass(~D,~choose,ctx,i,G.pieces(),x),
    Radix.prefix_count(Nat.sub(d,i),Radix.phase_after(1n+i,Cells.column_count(R.state_bag(x)))))

def extension(+turns: Nat, +pad: Nat, +remaining: Nat) ->
  {Nat.mul(Radix.prefix_count(turns,remaining),Radix.prefix_count(pad,Radix.phase_after(turns,remaining))) ==
    Radix.prefix_count(Nat.add(turns,pad),remaining) : Nat}:
  match turns remaining:
    case 0n +k: A.add_zero(Radix.prefix_count(pad,k))
    case 1n++n 0n:
      %extension(n,pad,6n) :
        {Nat.mul(Radix.prefix_count(1n+n,0n),Radix.prefix_count(pad,Radix.phase_after(n,6n))) == Nat.mul(7n,_) : Nat}
      A.mul_assoc(7n,Radix.prefix_count(n,6n),Radix.prefix_count(pad,Radix.phase_after(n,6n)))
    case 1n++n 1n++k:
      %extension(n,pad,k) :
        {Nat.mul(Radix.prefix_count(1n+n,1n+k),Radix.prefix_count(pad,Radix.phase_after(n,k))) == Nat.mul(1n+k,_) : Nat}
      A.mul_assoc(1n+k,Radix.prefix_count(n,k),Radix.prefix_count(pad,Radix.phase_after(n,k)))

# Guarantees: each scaled numerator uses exactly the denominator of draw
# d+1, for every i <= d and every initial bag width across any intervening refill.
law first_loss_common_denominator:
  for +d: Nat
  for +i: Nat
  for +k: Nat
  for bound: {Nat.is_le(i,d) == True{} : Bool}
  {Nat.mul(Radix.prefix_count(1n+i,k),Radix.prefix_count(Nat.sub(d,i),Radix.phase_after(1n+i,k))) ==
    Radix.prefix_count(1n+d,k) : Nat}
def first_loss_common_denominator(d,i,k,bound):
  Equal.trans(Nat,Nat.mul(Radix.prefix_count(1n+i,k),Radix.prefix_count(Nat.sub(d,i),Radix.phase_after(1n+i,k))),
    Radix.prefix_count(1n+Nat.add(i,Nat.sub(d,i)),k),Radix.prefix_count(1n+d,k),extension(1n+i,Nat.sub(d,i),k),
    Equal.cong(Nat,Nat,n => Radix.prefix_count(1n+n,k),Nat.add(i,Nat.sub(d,i)),d,A.sub_partition(d,i,bound)))

# The newest coefficient already has the common denominator. The two
# nonnegative weight vectors encode the two sides of a signed rational
# relation after clearing the common denominator of the weights.
def older(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~weights: Nat -> Nat, +ctx: D, +x: G.State, +d: Nat, size: Nat) -> Nat:
  match size:
    case 0n: 0n
    case 1n++i: Nat.add(Nat.mul(scaled(~D,~choose,ctx,x,d,i),weights(i)),older(~D,~choose,~weights,ctx,x,d,i))

def Relation(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~left: Nat -> Nat, ~right: Nat -> Nat,
  +ctx: D, +d: Nat, +lead: Nat, +x: G.State) -> Data:
  {Nat.add(Nat.mul(W.mass(~D,~choose,ctx,d,G.pieces(),x),1n+lead),older(~D,~choose,~left,ctx,x,d,d)) ==
    older(~D,~choose,~right,ctx,x,d,d) : Nat}

def padded_zero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +d: Nat, +i: Nat,
  zero: Cut.Zero(~D,~choose,ctx,x,i)) -> {scaled(~D,~choose,ctx,x,d,i) == 0n : Nat}:
  Equal.cong(Nat,Nat,k => Nat.mul(k,Radix.prefix_count(Nat.sub(d,i),Radix.phase_after(1n+i,Cells.column_count(R.state_bag(x))))),
    W.mass(~D,~choose,ctx,i,G.pieces(),x),0n,zero)


# Keep the initial window as a single natural checksum. It is zero
# exactly when every nonnegative summand is zero. This also lets the
# linear proof use the same finite certificate for both signed sides.
def checksum(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, size: Nat) -> Nat:
  match size:
    case 0n: 0n
    case 1n++i: Nat.add(W.mass(~D,~choose,ctx,i,G.pieces(),x),checksum(~D,~choose,ctx,x,i))

# A nonzero sum gives one index needing a zero proof. A functional
# initial window is therefore consumed just once.
def Hit(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +size: Nat) -> Data:
  Sigma<&2,&2,Nat,i => Sigma<&2,&2,{Nat.is_lt(i,size) == True{} : Bool},_ => Cut.Late(~D,~choose,ctx,i,x)>>

def older_hit(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +size: Nat,
  h: Hit(~D,~choose,ctx,x,size)) -> Hit(~D,~choose,ctx,x,1n+size):
  (+i,before,bad) = h
  (i,A.le_lt(i,size,A.le_trans(i,1n+i,size,A.le_step(i,i,A.le_refl(i)),A.lt_succ_le(i,size,before))),bad)

def hit_case(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +size: Nat,
  which: Either<&2,&2,Cut.Zero(~D,~choose,ctx,x,size),Cut.Late(~D,~choose,ctx,size,x)>,
  bad: {Nat.is_eq(0n,checksum(~D,~choose,ctx,x,1n+size)) == False{} : Bool},
  recurse: {Nat.is_eq(0n,checksum(~D,~choose,ctx,x,size)) == False{} : Bool} -> Hit(~D,~choose,ctx,x,size)) ->
  Hit(~D,~choose,ctx,x,1n+size):
  match which:
    case Inr{now}: (size,A.le_lt(size,size,A.le_refl(size)),now)
    case Inl{zero}:
      older_hit(~D,~choose,ctx,x,size,recurse(Safety.positive_tail(W.mass(~D,~choose,ctx,size,G.pieces(),x),checksum(~D,~choose,ctx,x,size),
        Equal.cong(Nat,Bool,v => Nat.is_eq(0n,v),W.mass(~D,~choose,ctx,size,G.pieces(),x),0n,zero),bad)))

def hit(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +size: Nat,
  bad: {Nat.is_eq(0n,checksum(~D,~choose,ctx,x,size)) == False{} : Bool}) -> Hit(~D,~choose,ctx,x,size):
  match size:
    case 0n: Empty.absurd(Hit(~D,~choose,ctx,x,0n),A.false_true(Equal.sym(Bool,True{},False{},bad)))
    case 1n++i: hit_case(~D,~choose,ctx,x,i,Cut.decide(W.mass(~D,~choose,ctx,i,G.pieces(),x)),bad,tail => hit(~D,~choose,ctx,x,i,tail))

def no_hit(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +size: Nat,
  window: Cut.InitialZeros(~D,~choose,ctx,x,size), why: Hit(~D,~choose,ctx,x,size)) -> Empty:
  (+i,lt,positive) = why
  +val = W.mass(~D,~choose,ctx,i,G.pieces(),x)
  A.false_true(Equal.trans(Bool,False{},Nat.is_eq(0n,val),True{},Equal.sym(Bool,Nat.is_eq(0n,val),False{},positive),
    Equal.cong(Nat,Bool,k => Nat.is_eq(0n,k),val,0n,window(i,lt))))

def known_older(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~weights: Nat -> Nat,
  +ctx: D, +x: G.State, +d: Nat, +size: Nat, +sum: {checksum(~D,~choose,ctx,x,size) == 0n : Nat}) ->
  {older(~D,~choose,~weights,ctx,x,d,size) == 0n : Nat}:
  match size:
    case 0n: {==}
    case 1n++i:
      +a = W.mass(~D,~choose,ctx,i,G.pieces(),x)
      +b = checksum(~D,~choose,ctx,x,i)
      A.add_equal(Nat.mul(scaled(~D,~choose,ctx,x,d,i),weights(i)),0n,older(~D,~choose,~weights,ctx,x,d,i),0n,
        Equal.cong(Nat,Nat,v => Nat.mul(v,weights(i)),scaled(~D,~choose,ctx,x,d,i),0n,
          padded_zero(~D,~choose,ctx,x,d,i,A.left_of_add_eq_zero(a,b,sum))),
        known_older(~D,~choose,~weights,ctx,x,d,i,A.right_of_add_eq_zero(a,b,sum)))

def leading(+v: Nat, +lead: Nat, prod: {Nat.mul(v,1n+lead) == 0n : Nat}) -> {v == 0n : Nat}:
  match v:
    case 0n: {==}
    case 1n++k: Empty.absurd({1n+k == 0n : Nat},A.succ_ne_zero(Nat.add(lead,Nat.mul(k,1n+lead)),prod))

# A one-sided local bound is sufficient: the newest weighted loss plus
# arbitrary nonnegative older terms may be *at most* a nonnegative
# combination of older losses. Equality is the ordinary signed recurrence.
def Upper(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~left: Nat -> Nat, ~right: Nat -> Nat,
  +ctx: D, +d: Nat, +lead: Nat, +x: G.State) -> Data:
  {Nat.is_le(Nat.add(Nat.mul(W.mass(~D,~choose,ctx,d,G.pieces(),x),1n+lead),older(~D,~choose,~left,ctx,x,d,d)),
    older(~D,~choose,~right,ctx,x,d,d)) == True{} : Bool}

def upper_zero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~left: Nat -> Nat, ~right: Nat -> Nat,
  +ctx: D, +d: Nat, +lead: Nat, +x: G.State, window: Cut.InitialZeros(~D,~choose,ctx,x,d),
  upper: Upper(~D,~choose,~left,~right,ctx,d,lead,x)) -> Cut.Zero(~D,~choose,ctx,x,d):
  sum = Safety.forced_zero(checksum(~D,~choose,ctx,x,d),bad => no_hit(~D,~choose,ctx,x,d,window,hit(~D,~choose,ctx,x,d,bad)))
  +prod = Nat.mul(W.mass(~D,~choose,ctx,d,G.pieces(),x),1n+lead)
  +lhs = older(~D,~choose,~left,ctx,x,d,d)
  +rhs = older(~D,~choose,~right,ctx,x,d,d)
  leading(W.mass(~D,~choose,ctx,d,G.pieces(),x),lead,A.left_of_add_eq_zero(prod,lhs,Clear.le_zero(Nat.add(prod,lhs),
    A.le_right(Nat.add(prod,lhs),rhs,0n,known_older(~D,~choose,~right,ctx,x,d,d,sum),upper))))

# Guarantees: a local rational upper recurrence on reachable states gives the
# project root from its finite empty-board zero window, with no class matrix.
law first_loss_rational_upper_play:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~left: Nat -> Nat
  for ~right: Nat -> Nat
  for +ctx: D
  for +d: Nat
  for +lead: Nat
  for early: Cut.InitialZeros(~D,~choose,ctx,G.init(),d)
  for local: @+rev: +List<G.Piece> -> @+x: G.State -> Cut.Path(~D,~choose,ctx,G.init(),rev,x) ->
    Upper(~D,~choose,~left,~right,ctx,d,lead,x)
  Root.InfinitePlay()
def first_loss_rational_upper_play(D,choose,left,right,ctx,d,lead,early,local):
  Cut.first_loss_cutoff_infinite_play(~D,~choose,ctx,d,early,+rev => +x => path => window =>
    upper_zero(~D,~choose,~left,~right,ctx,d,lead,x,window,local(rev,x,path)))

# Guarantees: an exact signed recurrence on reachable states is a special
# case. The initial window and every coefficient belong to the same policy.
law first_loss_rational_recurrence_play:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~left: Nat -> Nat
  for ~right: Nat -> Nat
  for +ctx: D
  for +d: Nat
  for +lead: Nat
  for early: Cut.InitialZeros(~D,~choose,ctx,G.init(),d)
  for local: @+rev: +List<G.Piece> -> @+x: G.State -> Cut.Path(~D,~choose,ctx,G.init(),rev,x) ->
    Relation(~D,~choose,~left,~right,ctx,d,lead,x)
  Root.InfinitePlay()
def first_loss_rational_recurrence_play(D,choose,left,right,ctx,d,lead,early,local):
  first_loss_rational_upper_play(~D,~choose,~left,~right,ctx,d,lead,early,+rev => +x => path =>
    A.le_right(Nat.add(Nat.mul(W.mass(~D,~choose,ctx,d,G.pieces(),x),1n+lead),older(~D,~choose,~left,ctx,x,d,d)),
      Nat.add(Nat.mul(W.mass(~D,~choose,ctx,d,G.pieces(),x),1n+lead),older(~D,~choose,~left,ctx,x,d,d)),
      older(~D,~choose,~right,ctx,x,d,d),local(rev,x,path),
      A.le_refl(Nat.add(Nat.mul(W.mass(~D,~choose,ctx,d,G.pieces(),x),1n+lead),older(~D,~choose,~left,ctx,x,d,d)))))
