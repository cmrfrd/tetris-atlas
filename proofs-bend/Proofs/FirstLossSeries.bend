# First-loss generating functions for a fixed online Tetris policy
#
# Question. Can a short algebraic certificate prove that a single policy plays
# forever from the empty 20 x 10 board against every legal seven-bag stream?
# This file computes exact finite coefficients and develops the zero test.
# A statewise rational recurrence propagates to all piece horizons. The infinite
# sum is specified below, and a small order for a concrete policy remains open. A TODO names a missing mathematical result, never a proof premise.
#
# 1. State, policy and seed
# x is a settled board and its bag mask before the next reveal. x0 = G.init().
# The goal is to find one F that works for every stream, chosen before the seed s.
# A fixed F sees only the visible turn (board, current piece, remaining mask).
# It returns a rotation and column. A scalar afterboard value induces such an F
# by scoring legal successors and resolving ties in a fixed order. If no move
# survives, play loses. The code counts an invalid selected action as policy
# failure as well. For a legal policy the failure event is exactly top-out.
# G.draw consumes the piece. G.play then hard-drops it, clears full rows and
# checks loss after clearing. The next reveal refills an exhausted bag.
#
# Draw a uniform seed s in [0,1) and set u = s. Refill an empty bag
# and list its k pieces in fixed order. Reveal index floor(k*u), remove it,
# and set u := k*u - floor(k*u). The player never sees u. Every legal finite
# prefix gets a half-open interval of positive width. This finite-prefix
# property suffices even at ambiguous endpoints of an infinite digit expansion.
# One can encode the board by its 200 bits divided as an integer by 2^200,
# and the seven-bit bag mask by its integer divided by 128. Retaining exact
# digits makes both encodings injective. The seed drives the draws alone.
# No floating-point seed, transition matrix or neural approximation is needed.
#
# 2. From a sequence to its Taylor coefficient
# For a seed s let a_t be 1 on a successful turn and 0 from the first failure
# onward. The first-failure indicator on turn n >= 1 is
#   I_n(F,s) = (product of a_t for 1 <= t < n) * (1 - a_n).
# The empty product is 1. At most one of these indicators is 1 per play.
# From x0 write n = 7q+r, 0 <= r < 7. There are C_n = 5040^q * 7!/(7-r)!
# equiprobable prefixes. An exact unrolling uses one midpoint per interval:
#   p_n(x0) = sum over j=0..C_n-1 of I_n(F,(2j+1)/(2*C_n)) / C_n.
# Equivalently divide the count of first-failing prefixes by C_n. On a partial
# bag the denominator starts with the actual legal draw count at x. Draws that
# lose early still belong to the sample space of legal input sequences.
# If W_n is survival probability through turn n, W_0 = 1 and
# p_n = W_(n-1) - W_n. Summing p_1 through p_n gives exactly 1 - W_n.
#
# 3. Generating function and the local test
# Let T_x be the first failure time, or infinity for an infinite play.
# The Taylor variable z discounts time. Each p_n is the nth Taylor
# coefficient at z=0, with G_x^(n)(0) = n! * p_n(x).
#   G_x(z) = sum over n >= 1 of p_n(x)*z^n,  p_n(x) = Pr(T_x = n).
# Define loss(x) as the fraction of draws that fail immediately. For a function
# f, let (T f)(x) be the sum of f(y) over all surviving reveals, divided by the
# number of ALL legal reveals. Repeated successors retain their multiplicity.
#   p_1 = loss,   p_(n+1) = T p_n,   G(z) = z * (loss + T G(z)).
# For 0 < z < 1 the last update contracts by at most z in the maximum norm.
# At z=1 the series itself gives eventual failure probability. A safe cycle
# can make the undiscounted local equation alone admit several solutions.
# At any single 0 < z <= 1, exact zero at x0 is equivalent to universal
# survival because any losing play has a finite failing prefix of positive mass.
# Equivalently, find one F for which the following exact quantity is zero.
#   sum over n >= 1 of (z^n / C_n) * sum over j=0..C_n-1 of I_n(F,(j+1/2)/C_n).
# Finite truncations and sampled zeros leave later coefficients undetermined.
#
# An optional continuous-time description keeps the same discrete moves.
# Let U(t,x) be survival through an independent Poisson(t) number of turns:
#   U(t) = exp(-t) * sum over n >= 0 of (t^n / n!) * T^n 1.
# Here 1 is the constant-one state function. Differentiation gives
#   U(0) = 1,   U'(t) = T U(t) - U(t).
# For t > 0 every finite horizon gets positive weight, so U(t,x0) = 1
# gives the same universal safety test. This is an analytical identity.
# The executable proofs below use exact integer counts on discrete turns.

import Base
import ./Arithmetic.bend as A
import ./Bag.bend as Bag
import ./BagCount.bend as Count
import ./Cycles.bend as Cycles
import ./FullClear.bend as Clear
import ./MaskHistory.bend as Mask
import ../Tetris/Cells.bend as Cells
import ../Tetris/Equality.bend as Keys
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/State.bend as State
import ../Tetris/Value.bend as V

# 3. First-loss coefficients on individual turns

# Natural numerators avoid rounding small nonzero probabilities to zero.
# The denominator is the number of possible input prefixes, including suffix
# completions after an earlier failure. Zero saved pieces means a fresh bag.
def prefix_count(turns: Nat, remaining: Nat) -> Nat:
  match turns remaining:
    case 0n _: 1n
    case 1n+n 0n: Nat.mul(G.piece_count(),prefix_count(n,Nat.sub(G.piece_count(),1n)))
    case 1n+n 1n++k: Nat.mul(1n+k,prefix_count(n,k))

# 'offset' counts successful placements before the turn on which failure is
# measured. A failure before that last turn contributes zero to its numerator.
def loss_branch(failed: Nat, next: G.State -> Nat, step: Maybe<&2,G.Outcome>) -> Nat:
  match step:
    case None{}: 0n
    case Some{G.Invalid{}}: failed
    case Some{G.TopOut{}}: failed
    case Some{G.Played{state,lines}}: next(state)

def sum_terms(~term: G.Piece -> Nat, pieces: +List<G.Piece>) -> Nat:
  match pieces:
    case Nil{}: 0n
    case Con{piece,rest}: Nat.add(term(piece),sum_terms(~term,rest))

def sum_draws(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~next: D -> G.State -> Nat,
  +ctx: D, +failed: Nat, +state: G.State) -> Nat:
  sum_terms(~(p => loss_branch(failed,y => next(ctx,y),V.step(~D,~choose,ctx,G.draw(state,p)))),G.pieces())

def loss_count(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, offset: Nat, +ctx: D, state: G.State) -> Nat:
  match offset:
    case 0n: sum_draws(~D,~choose,~(c => y => 0n),ctx,1n,state)
    case 1n+n: sum_draws(~D,~choose,~(c => y => loss_count(~D,~choose,n,c,y)),ctx,0n,state)

# Count mask bits structurally, the same operation used by the exact draw
# and mask-preservation proofs below.
type Coefficient is Data:
  Coefficient{first_losses: Nat, legal_prefixes: Nat}

def coefficient(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +offset: Nat, ctx: D, +state: G.State) -> Coefficient:
  Coefficient{loss_count(~D,~choose,offset,ctx,state),prefix_count(1n+offset,Cells.column_count(State.state_bag(state)))}

# Guarantees: a last remaining piece is forced, and an exhausted bag refills before the following draw.
law first_loss_prefix_refill:
  {prefix_count(2n,1n) == 7n : Nat} & {prefix_count(2n,0n) == 42n : Nat}
def first_loss_prefix_refill():
  ({==},{==})

# A physical example. A nineteen-cell stack in column 0 tops out on O; the
# vertical I goes in column 1. With just O and I left, O,I fails on turn 1
# and I,O fails on turn 2. The second coefficient counts only the latter.
def example_move(ctx: Unit, turn: G.Turn) -> P.AtlasMove:
  match turn:
    case G.Turn{board,bag,G.I{}}: P.AtlasMove{G.R90{},1n}
    case _: P.AtlasMove{G.R0{},0n}

def two_piece_stack() -> G.State:
  G.State{G.Board{524287,0,0,0,0,0,0,0,0,0},U32.or(G.piece_mask(G.O{}),G.piece_mask(G.I{}))}

# Guarantees: exact first-loss mass splits 1/2, 1/2, 0 across the first three turns of this fixture.
law first_loss_on_distinct_turns:
  {coefficient(~Unit,~example_move,0n,Unit{},two_piece_stack()) == Coefficient{1n,2n} : Coefficient} &
  {coefficient(~Unit,~example_move,1n,Unit{},two_piece_stack()) == Coefficient{1n,2n} : Coefficient} &
  {coefficient(~Unit,~example_move,2n,Unit{},two_piece_stack()) == Coefficient{0n,14n} : Coefficient}
def first_loss_on_distinct_turns():
  ({==},{==},{==})

# Guarantees: the fixture has zero first losses on every turn after turn two.
law first_loss_fixture_tail:
  for offset: Nat
  {loss_count(~Unit,~example_move,1n+(1n+offset),Unit{},two_piece_stack()) == 0n : Nat}
def first_loss_fixture_tail(offset):
  {==}

# Thus its series is (z + z^2)/2. Its smallest homogeneous recurrence valid
# from p_1 has order two: p_(n+2)=0 works for all n >= 1. An order-one rule
# would need multiplier 1 to get p_2 from p_1, and 0 to get p_3 from p_2.

# 4. Recurrences and the finite zero test
# Fix a policy (including any ties) and an invariant domain containing x0.
# A degree-d identity T^d loss = c_0 loss + ... + c_(d-1) T^(d-1) loss
# on that domain propagates under T. The p_n are probabilities: clearing
# the horizon-dependent denominators matters when testing an identity on
# integer counts. Zero itself is invariant under that positive rescaling.
# Equivalently G_x is rational with a denominator dividing
# 1 - c_(d-1)*z - ... - c_0*z^d and a numerator of degree at most d.
# For computation, search the span of loss, T loss, T^2 loss, ... for the
# first exact dependence. A statewise proof makes the relation valid at
# every later horizon by applying T. No dense matrix is required.
#
# Abstract the zero test: a window holds d consecutive zero observations.
# Any homogeneous rational recurrence forces the next zero from this window,
# even if some coefficients are negative. The induction below needs only
# that implication. Index zero denotes the first coefficient, p_1.
def ZeroWindow(~Z: Nat -> Data, width: Nat, +start: Nat) -> Data:
  match width:
    case 0n: Unit
    case 1n+w: Sigma<&2,&2,Z(start),_ => ZeroWindow(~Z,w,1n+start)>

def align_next(~Z: Nat -> Data, +w: Nat, +start: Nat, last: Z(1n+Nat.add(w,start))) -> Z(Nat.add(w,1n+start)):
  %Equal.sym(Nat,Nat.add(w,1n+start),1n+Nat.add(w,start),A.add_succ(w,start)) : Z(_)
  last

def extend_window(~Z: Nat -> Data, width: Nat, +start: Nat,
  window: ZeroWindow(~Z,width,start), last: Z(Nat.add(width,start))) -> ZeroWindow(~Z,1n+width,start):
  match width:
    case 0n: (last,Unit{})
    case 1n++w:
      (first,rest) = window
      (first,extend_window(~Z,w,1n+start,rest,align_next(~Z,w,start,last)))

def window_head(~Z: Nat -> Data, +w: Nat, +start: Nat, window: ZeroWindow(~Z,1n+w,start)) -> Z(start):
  (first,rest) = window
  first

def shift_window(~Z: Nat -> Data, +w: Nat, +start: Nat, prior: ZeroWindow(~Z,1n+w,start),
  last: Z(1n+Nat.add(w,start))) -> ZeroWindow(~Z,1n+w,1n+start):
  (first,rest) = prior
  extend_window(~Z,w,1n+start,rest,align_next(~Z,w,start,last))

def window_at(~Z: Nat -> Data, ~width_minus_one: Nat,
  ~extend: @+start: Nat -> ZeroWindow(~Z,1n+width_minus_one,start) -> Z(Nat.add(1n+width_minus_one,start)),
  initial: ZeroWindow(~Z,1n+width_minus_one,0n), offset: Nat) -> ZeroWindow(~Z,1n+width_minus_one,offset):
  match offset:
    case 0n: initial
    case 1n++i:
      +prior = window_at(~Z,~width_minus_one,~extend,initial,i)
      shift_window(~Z,width_minus_one,i,prior,extend(i,prior))

# Guarantees: a certified zero-preserving recurrence and d initial zero coefficients force every coefficient to vanish.
law first_loss_recurrence_zero:
  for ~Z: Nat -> Data
  for ~width_minus_one: Nat
  for ~extend: @+start: Nat -> ZeroWindow(~Z,1n+width_minus_one,start) -> Z(Nat.add(1n+width_minus_one,start))
  for +initial: ZeroWindow(~Z,1n+width_minus_one,0n)
  for +offset: Nat
  Z(offset)
def first_loss_recurrence_zero(Z,width_minus_one,extend,initial,offset):
  window_head(~Z,width_minus_one,offset,window_at(~Z,~width_minus_one,~extend,initial,offset))

# 5. Bridge to online safety. Read a zero coefficient at one legal reveal.
# Every numerator is a sum of natural numbers, so a zero sum has no positive
# branch. Quantifying over all offsets makes this fact stable under one move.
# For fixed F, let K_F be the states where all these counts are zero. Every
# legal reveal from K_F survives and returns to K_F. Conversely, every live
# set closed under F has safe prefixes by induction, hence lies in K_F.
# This identifies the largest such set. Many smaller closed sets can provide
# certificates for the same initial state.
def impossible_zero(+n: Nat, eq: {1n+n == 0n : Nat}) -> Empty:
  A.false_true(Equal.cong(Nat,Bool,k => Nat.is_eq(k,0n),1n+n,0n,eq))

def split_zero(+a: Nat, +b: Nat, zero: {Nat.add(a,b) == 0n : Nat}) -> {a == 0n : Nat} & {b == 0n : Nat}:
  match a:
    case 0n: ({==},zero)
    case 1n+k: Empty.absurd({1n+k == 0n : Nat} & {b == 0n : Nat},impossible_zero(Nat.add(k,b),zero))

def member_term(~term: G.Piece -> Nat, +p: G.Piece, +head: G.Piece, +rest: +List<G.Piece>,
  parts: {term(head) == 0n : Nat} & {sum_terms(~term,rest) == 0n : Nat}, member: Keys.Member(G.Piece,p,Con{head,rest}),
  descend: Keys.Member(G.Piece,p,rest) -> {sum_terms(~term,rest) == 0n : Nat} -> {term(p) == 0n : Nat}) -> {term(p) == 0n : Nat}:
  match parts member:
    case (first,tail) Inl{same}: Equal.trans(Nat,term(p),term(head),0n,Equal.cong(G.Piece,Nat,term,p,head,same),first)
    case (first,tail) Inr{later}: descend(later,tail)

def zero_term(~term: G.Piece -> Nat, +p: G.Piece, pieces: +List<G.Piece>,
  member: Keys.Member(G.Piece,p,pieces), zero: {sum_terms(~term,pieces) == 0n : Nat}) -> {term(p) == 0n : Nat}:
  match pieces:
    case Nil{}: Empty.absurd({term(p) == 0n : Nat},member)
    case Con{+head,+rest}:
      member_term(~term,p,head,rest,split_zero(term(head),sum_terms(~term,rest),zero),member,
        later => tail => zero_term(~term,p,rest,later,tail))

def AllCountsZero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State) -> Type:
  @+n: Nat -> {loss_count(~D,~choose,n,ctx,x) == 0n : Nat}

def branch_count(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, offset: Nat, ctx: D, step: Maybe<&2,G.Outcome>) -> Nat:
  match offset:
    case 0n: loss_branch(1n,y => 0n,step)
    case 1n+n: loss_branch(0n,y => loss_count(~D,~choose,n,ctx,y),step)

def branch_zero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +p: G.Piece, +offset: Nat,
  zero: {loss_count(~D,~choose,offset,ctx,x) == 0n : Nat}) ->
  {branch_count(~D,~choose,offset,ctx,V.step(~D,~choose,ctx,G.draw(x,p))) == 0n : Nat}:
  match offset:
    case 0n:
      zero_term(~(piece => loss_branch(1n,y => 0n,V.step(~D,~choose,ctx,G.draw(x,piece)))),
        p,G.pieces(),Bag.piece_member(p),zero)
    case 1n++n:
      zero_term(~(piece => loss_branch(0n,y => loss_count(~D,~choose,n,ctx,y),V.step(~D,~choose,ctx,G.draw(x,piece)))),
        p,G.pieces(),Bag.piece_member(p),zero)

def safe_step(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +step: Maybe<&2,G.Outcome>,
  +tail: +List<G.Piece>, zeros: @+n: Nat -> {branch_count(~D,~choose,n,ctx,step) == 0n : Nat},
  descend: @+y: G.State -> AllCountsZero(~D,~choose,ctx,y) -> {V.run(~D,~choose,ctx,tail)(y) == True{} : Bool}) ->
  {P.resume(V.run(~D,~choose,ctx,tail),step) == True{} : Bool}:
  match step:
    case None{}: {==}
    case Some{G.Invalid{}}: Empty.absurd({False{} == True{} : Bool},impossible_zero(0n,zeros(0n)))
    case Some{G.TopOut{}}: Empty.absurd({False{} == True{} : Bool},impossible_zero(0n,zeros(0n)))
    case Some{G.Played{+y,lines}}: descend(y,n => zeros(1n+n))

# Guarantees: zero first-loss counts at every offset imply safety of this same online policy on every finite legal input.
law first_loss_zero_survives:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +pieces: +List<G.Piece>
  for +x: G.State
  for zero: AllCountsZero(~D,~choose,ctx,x)
  {V.run(~D,~choose,ctx,pieces)(x) == True{} : Bool}
def first_loss_zero_survives(D,choose,ctx,pieces,x,zero):
  match pieces:
    case Nil{}: {==}
    case Con{+p,+rest}:
      safe_step(~D,~choose,ctx,V.step(~D,~choose,ctx,G.draw(x,p)),rest,
        n => branch_zero(~D,~choose,ctx,x,p,n,zero(n)),
        y => live => first_loss_zero_survives(~D,~choose,ctx,rest,y,live))

def AllPrefixesSafe(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State) -> Type:
  @+pieces: +List<G.Piece> -> {V.run(~D,~choose,ctx,pieces)(x) == True{} : Bool}

def terms_vanish(~term: G.Piece -> Nat, ~zero: @+p: G.Piece -> {term(p) == 0n : Nat}, pieces: +List<G.Piece>) ->
  {sum_terms(~term,pieces) == 0n : Nat}:
  match pieces:
    case Nil{}: {==}
    case Con{+head,+rest}:
      %Equal.sym(Nat,term(head),0n,zero(head)) : {Nat.add(_,sum_terms(~term,rest)) == 0n : Nat}
      terms_vanish(~term,~zero,rest)

def safe_branch_count(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +step: Maybe<&2,G.Outcome>,
  failed: Nat, next: G.State -> Nat,
  safe: @+tail: +List<G.Piece> -> {P.resume(V.run(~D,~choose,ctx,tail),step) == True{} : Bool},
  descend: @+y: G.State -> AllPrefixesSafe(~D,~choose,ctx,y) -> {next(y) == 0n : Nat}) ->
  {loss_branch(failed,next,step) == 0n : Nat}:
  match step:
    case None{}: {==}
    case Some{G.Invalid{}}: Empty.absurd({failed == 0n : Nat},A.false_true(safe([])))
    case Some{G.TopOut{}}: Empty.absurd({failed == 0n : Nat},A.false_true(safe([])))
    case Some{G.Played{+y,lines}}: descend(y,safe)

# Apply prefix safety separately to each possible first reveal and suffix.
# Guarantees: any fixed policy safe on all finite prefixes has zero first-loss count at every offset.
law first_loss_survival_zero:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~ctx: D
  for ~x: G.State
  for ~safe: AllPrefixesSafe(~D,~choose,ctx,x)
  for offset: Nat
  {loss_count(~D,~choose,offset,ctx,x) == 0n : Nat}
def first_loss_survival_zero(D,choose,ctx,x,safe,offset):
  match offset:
    case 0n:
      terms_vanish(~(p => loss_branch(1n,y => 0n,V.step(~D,~choose,ctx,G.draw(x,p)))),
        ~(p => safe_branch_count(~D,~choose,ctx,V.step(~D,~choose,ctx,G.draw(x,p)),1n,y => 0n,
          tail => safe(Con{p,tail}),y => onward => {==})),G.pieces())
    case 1n++n:
      terms_vanish(~(p => loss_branch(0n,y => loss_count(~D,~choose,n,ctx,y),V.step(~D,~choose,ctx,G.draw(x,p)))),
        ~(p => safe_branch_count(~D,~choose,ctx,V.step(~D,~choose,ctx,G.draw(x,p)),0n,y => loss_count(~D,~choose,n,ctx,y),
          tail => safe(Con{p,tail}),y => onward => first_loss_survival_zero(~D,~choose,~ctx,~y,~onward,n))),G.pieces())

# 6. Algebraic certificate for the actual initial state
# Z(i) means that the exact numerator of p_(i+1)(x0) is zero. The closure
# of each length-d zero window is the part a polynomial identity must supply.
# This theorem composes window induction with the game's prefix-safety proof.
def NewGameZero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ctx: D, i: Nat) -> Data:
  {loss_count(~D,~choose,i,ctx,G.init()) == 0n : Nat}

# Guarantees: an order-d zero implication valid at every offset and d initial zeros certify every finite legal prefix from the empty board.
law first_loss_finite_certificate:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~ctx: D
  for ~w: Nat
  for ~extend: @+i: Nat -> ZeroWindow(~(j => NewGameZero(~D,~choose,ctx,j)),1n+w,i) -> NewGameZero(~D,~choose,ctx,Nat.add(1n+w,i))
  for +initial: ZeroWindow(~(j => NewGameZero(~D,~choose,ctx,j)),1n+w,0n)
  for pieces: +List<G.Piece>
  {V.run(~D,~choose,ctx,pieces)(G.init()) == True{} : Bool}
def first_loss_finite_certificate(D,choose,ctx,w,extend,initial,pieces):
  first_loss_zero_survives(~D,~choose,ctx,pieces,G.init(),
    i => first_loss_recurrence_zero(~(j => NewGameZero(~D,~choose,ctx,j)),~w,~extend,initial,i))

# 7. One-piece transfer of a statewise Taylor identity
def add_equal(+a: Nat, +b: Nat, +c: Nat, +d: Nat, ab: {a == b : Nat}, cd: {c == d : Nat}) ->
  {Nat.add(a,c) == Nat.add(b,d) : Nat}:
  %ab : {Nat.add(a,c) == Nat.add(_,d) : Nat}
  Equal.cong(Nat,Nat,v => Nat.add(a,v),c,d,cd)

def mul_sum(+a: Nat, +b: Nat, +w: Nat) ->
  {Nat.mul(Nat.add(a,b),w) == Nat.add(Nat.mul(a,w),Nat.mul(b,w)) : Nat}:
  match a:
    case 0n: {==}
    case 1n++k:
      %Equal.sym(Nat,Nat.mul(Nat.add(k,b),w),Nat.add(Nat.mul(k,w),Nat.mul(b,w)),mul_sum(k,b,w)) :
        {Nat.add(w,_) == Nat.add(Nat.add(w,Nat.mul(k,w)),Nat.mul(b,w)) : Nat}
      Equal.sym(Nat,Nat.add(Nat.add(w,Nat.mul(k,w)),Nat.mul(b,w)),
        Nat.add(w,Nat.add(Nat.mul(k,w),Nat.mul(b,w))),A.add_assoc(w,Nat.mul(k,w),Nat.mul(b,w)))

# If each term is w times a count plus a continuation, so is the total.
def sum_linear(~f: G.Piece -> Nat, ~l: G.Piece -> Nat, ~h: G.Piece -> Nat, ~w: Nat,
  ~each: @+p: G.Piece -> {f(p) == Nat.add(Nat.mul(l(p),w),h(p)) : Nat}, pieces: +List<G.Piece>) ->
  {sum_terms(~f,pieces) == Nat.add(Nat.mul(sum_terms(~l,pieces),w),sum_terms(~h,pieces)) : Nat}:
  match pieces:
    case Nil{}: {==}
    case Con{+p,+rest}:
      +ls = sum_terms(~l,rest)
      +hs = sum_terms(~h,rest)
      %Equal.sym(Nat,Nat.mul(Nat.add(l(p),ls),w),Nat.add(Nat.mul(l(p),w),Nat.mul(ls,w)),mul_sum(l(p),ls,w)) :
        {sum_terms(~f,Con{p,rest}) == Nat.add(_,Nat.add(h(p),hs)) : Nat}
      Equal.trans(Nat,sum_terms(~f,Con{p,rest}),
        Nat.add(Nat.add(Nat.mul(l(p),w),h(p)),Nat.add(Nat.mul(ls,w),hs)),
        Nat.add(Nat.add(Nat.mul(l(p),w),Nat.mul(ls,w)),Nat.add(h(p),hs)),
        add_equal(f(p),Nat.add(Nat.mul(l(p),w),h(p)),sum_terms(~f,rest),Nat.add(Nat.mul(ls,w),hs),
          each(p),sum_linear(~f,~l,~h,~w,~each,rest)),
        A.regroup(Nat.mul(l(p),w),h(p),Nat.mul(ls,w),hs))

def branch_linear(~f: G.State -> Nat, ~l: G.State -> Nat, ~h: G.State -> Nat, ~w: Nat,
  ~each: @+y: G.State -> {f(y) == Nat.add(Nat.mul(l(y),w),h(y)) : Nat},
  +a: Nat, +b: Nat, +c: Nat, failure: {a == Nat.add(Nat.mul(b,w),c) : Nat}, step: Maybe<&2,G.Outcome>) ->
  {loss_branch(a,f,step) == Nat.add(Nat.mul(loss_branch(b,l,step),w),loss_branch(c,h,step)) : Nat}:
  match step:
    case None{}: {==}
    case Some{G.Invalid{}}: failure
    case Some{G.TopOut{}}: failure
    case Some{G.Played{state,lines}}: each(state)

def turn(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~h: G.State -> Nat, +ctx: D, failed: Nat, x: G.State) -> Nat:
  sum_draws(~D,~choose,~(c => y => h(y)),ctx,failed,x)

def turn_linear(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~f: G.State -> Nat, ~l: G.State -> Nat,
  ~h: G.State -> Nat, ~w: Nat, ~each: @+y: G.State -> {f(y) == Nat.add(Nat.mul(l(y),w),h(y)) : Nat},
  +ctx: D, +a: Nat, +b: Nat, +c: Nat, failure: {a == Nat.add(Nat.mul(b,w),c) : Nat}, +x: G.State) ->
  {turn(~D,~choose,~f,ctx,a,x) == Nat.add(Nat.mul(turn(~D,~choose,~l,ctx,b,x),w),turn(~D,~choose,~h,ctx,c,x)) : Nat}:
  sum_linear(~(p => loss_branch(a,f,V.step(~D,~choose,ctx,G.draw(x,p)))),
    ~(p => loss_branch(b,l,V.step(~D,~choose,ctx,G.draw(x,p)))),
    ~(p => loss_branch(c,h,V.step(~D,~choose,ctx,G.draw(x,p)))),~w,
    ~(p => branch_linear(~f,~l,~h,~w,~each,a,b,c,failure,V.step(~D,~choose,ctx,G.draw(x,p)))),G.pieces())

def same_sum(~f: G.Piece -> Nat, ~g: G.Piece -> Nat, ~each: @+p: G.Piece -> {f(p) == g(p) : Nat},
  pieces: +List<G.Piece>) -> {sum_terms(~f,pieces) == sum_terms(~g,pieces) : Nat}:
  match pieces:
    case Nil{}: {==}
    case Con{+p,+rest}:
      add_equal(f(p),g(p),sum_terms(~f,rest),sum_terms(~g,rest),each(p),same_sum(~f,~g,~each,rest))


# Extend a first-failing input to a fixed common horizon. The selected move
# can fail only after a legal reveal. Its post-draw mask counts every legal
# suffix of the requested length even though the game itself has stopped.
def failed_with_suffix(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +pad: Nat,
  drawn: Maybe<&2,G.Turn>) -> Nat:
  match drawn:
    case None{}: 0n
    case Some{+t}: loss_branch(prefix_count(pad,Cells.column_count(State.turn_bag(t))),y => 0n,V.step(~D,~choose,ctx,Some{t}))

def extended_loss(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~pad: Nat, offset: Nat, +ctx: D, +x: G.State) -> Nat:
  match offset:
    case 0n: sum_terms(~(p => failed_with_suffix(~D,~choose,ctx,pad,G.draw(x,p))),G.pieces())
    case 1n+n: turn(~D,~choose,~(y => extended_loss(~D,~choose,~pad,n,ctx,y)),ctx,0n,x)

def padded_loss(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, pad: Nat, offset: Nat, ctx: D, x: G.State) -> Nat:
  match pad:
    case 0n: loss_count(~D,~choose,offset,ctx,x)
    case 1n+k: extended_loss(~D,~choose,~(1n+k),offset,ctx,x)

def padded_step(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +pad: Nat, +i: Nat, +ctx: D, +x: G.State) ->
  {turn(~D,~choose,~(y => padded_loss(~D,~choose,pad,i,ctx,y)),ctx,0n,x) == padded_loss(~D,~choose,pad,1n+i,ctx,x) : Nat}:
  match pad:
    case 0n: {==}
    case 1n+k: {==}

# At width w every term counts words of i+w+1 draws. The observable for
# turn i+1 has w suffix draws, and the last term has none. Index zero in
# weights is the coefficient of the newest term, index one its predecessor.
# Two natural weight vectors on opposite sides represent signed rationals
# after multiplying through by one common positive denominator.
def combination(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~weights: Nat -> Nat,
  width: Nat, +i: Nat, +ctx: D, +x: G.State) -> Nat:
  match width:
    case 0n: Nat.mul(loss_count(~D,~choose,i,ctx,x),weights(0n))
    case 1n++w:
      Nat.add(Nat.mul(padded_loss(~D,~choose,1n+w,i,ctx,x),weights(1n+w)),combination(~D,~choose,~weights,w,1n+i,ctx,x))

def empty_branch(step: Maybe<&2,G.Outcome>) -> {loss_branch(0n,y => 0n,step) == 0n : Nat}:
  match step:
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}
    case Some{G.Played{y,lines}}: {==}

def turn_empty(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State) ->
  {turn(~D,~choose,~(y => 0n),ctx,0n,x) == 0n : Nat}:
  terms_vanish(~(p => loss_branch(0n,y => 0n,V.step(~D,~choose,ctx,G.draw(x,p)))),
    ~(p => empty_branch(V.step(~D,~choose,ctx,G.draw(x,p)))),G.pieces())

def shift_combination(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~weights: Nat -> Nat,
  +width: Nat, +i: Nat, +ctx: D, +x: G.State) ->
  {turn(~D,~choose,~(y => combination(~D,~choose,~weights,width,i,ctx,y)),ctx,0n,x) ==
   combination(~D,~choose,~weights,width,1n+i,ctx,x) : Nat}:
  match width:
    case 0n:
      +f = loss_count(~D,~choose,1n+i,ctx,x)
      +k = weights(0n)
      %A.add_zero(Nat.mul(f,k)) :
        {turn(~D,~choose,~(y => combination(~D,~choose,~weights,0n,i,ctx,y)),ctx,0n,x) == _ : Nat}
      %turn_empty(~D,~choose,ctx,x) :
        {turn(~D,~choose,~(y => combination(~D,~choose,~weights,0n,i,ctx,y)),ctx,0n,x) == Nat.add(Nat.mul(f,k),_) : Nat}
      turn_linear(~D,~choose,~(y => combination(~D,~choose,~weights,0n,i,ctx,y)),~(y => loss_count(~D,~choose,i,ctx,y)),~(y => 0n),~k,
        ~(y => Equal.sym(Nat,Nat.add(Nat.mul(loss_count(~D,~choose,i,ctx,y),k),0n),Nat.mul(loss_count(~D,~choose,i,ctx,y),k),A.add_zero(Nat.mul(loss_count(~D,~choose,i,ctx,y),k)))),
        ctx,0n,0n,0n,{==},x)
    case 1n++w:
      %padded_step(~D,~choose,1n+w,i,ctx,x) :
        {turn(~D,~choose,~(y => combination(~D,~choose,~weights,1n+w,i,ctx,y)),ctx,0n,x) ==
         Nat.add(Nat.mul(_,weights(1n+w)),combination(~D,~choose,~weights,w,1n+(1n+i),ctx,x)) : Nat}
      %shift_combination(~D,~choose,~weights,w,1n+i,ctx,x) :
        {turn(~D,~choose,~(y => combination(~D,~choose,~weights,1n+w,i,ctx,y)),ctx,0n,x) ==
         Nat.add(Nat.mul(turn(~D,~choose,~(y => padded_loss(~D,~choose,1n+w,i,ctx,y)),ctx,0n,x),weights(1n+w)),_) : Nat}
      turn_linear(~D,~choose,~(y => combination(~D,~choose,~weights,1n+w,i,ctx,y)),~(y => padded_loss(~D,~choose,1n+w,i,ctx,y)),
        ~(y => combination(~D,~choose,~weights,w,1n+i,ctx,y)),~weights(1n+w),~(y => {==}),ctx,0n,0n,0n,{==},x)

# A domain may be exactly the reachable live states or an invariant superset.
# Only a successful legal play requires a membership witness for its successor.
def LiveIn(~inside: G.State -> Data, step: Maybe<&2,G.Outcome>) -> Data:
  match step:
    case None{}: Unit
    case Some{G.Invalid{}}: Unit
    case Some{G.TopOut{}}: Unit
    case Some{G.Played{y,lines}}: inside(y)

def Closed(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~ctx: D, ~inside: G.State -> Data) -> Type:
  @+x: G.State -> inside(x) -> @+p: G.Piece -> LiveIn(~inside,V.step(~D,~choose,ctx,G.draw(x,p)))

def live_equal(~inside: G.State -> Data, ~f: G.State -> Nat, ~g: G.State -> Nat,
  ~each: @+y: G.State -> inside(y) -> {f(y) == g(y) : Nat}, +step: Maybe<&2,G.Outcome>, member: LiveIn(~inside,step)) ->
  {loss_branch(0n,f,step) == loss_branch(0n,g,step) : Nat}:
  match step:
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}
    case Some{G.Played{+y,lines}}: each(y,member)

# 8. Common denominators across individual draws and bag refills
# phase_after counts unused pieces after the indicated number of legal draws.
# Zero unused pieces triggers the next seven-bag on the following draw.
def next_phase(remaining: Nat) -> Nat:
  match remaining:
    case 0n: 6n
    case 1n+n: n

def phase_after(turns: Nat, remaining: Nat) -> Nat:
  match turns:
    case 0n: remaining
    case 1n+n: phase_after(n,next_phase(remaining))

# Guarantees: extending a prefix multiplies its denominator by exactly the legal suffix count, including across any number of bag refills.
law first_loss_prefix_extension:
  for +turns: Nat
  for +pad: Nat
  for +remaining: Nat
  {Nat.mul(prefix_count(turns,remaining),prefix_count(pad,phase_after(turns,remaining))) == prefix_count(Nat.add(turns,pad),remaining) : Nat}
def first_loss_prefix_extension(turns,pad,remaining):
  match turns remaining:
    case 0n +k: A.add_zero(prefix_count(pad,k))
    case 1n++n 0n:
      %first_loss_prefix_extension(n,pad,6n) :
        {Nat.mul(prefix_count(1n+n,0n),prefix_count(pad,phase_after(n,6n))) == Nat.mul(7n,_) : Nat}
      Cycles.mul_assoc(7n,prefix_count(n,6n),prefix_count(pad,phase_after(n,6n)))
    case 1n++n 1n++k:
      %first_loss_prefix_extension(n,pad,k) :
        {Nat.mul(prefix_count(1n+n,1n+k),prefix_count(pad,phase_after(n,k))) == Nat.mul(1n+k,_) : Nat}
      Cycles.mul_assoc(1n+k,prefix_count(n,k),prefix_count(pad,phase_after(n,k)))

def nonempty_phase(+m: U32, +n: Nat, size: {Cells.column_count(m) == n : Nat}, nonempty: {U32.is_zero(m) == False{} : Bool}) ->
  {A.predecessor(n) == next_phase(n) : Nat}:
  match n:
    case 0n:
      Empty.absurd({0n == 6n : Nat},A.false_true(Equal.trans(Bool,False{},U32.is_zero(m),True{},
        Equal.sym(Bool,U32.is_zero(m),False{},nonempty),Equal.cong(U32,Bool,U32.is_zero,m,0,Clear.count_zero(m,size)))))
    case 1n+k: {==}

def mask_phase(+m: U32, empty: Bool, aligned: {U32.is_zero(m) == empty : Bool}) ->
  {A.predecessor(Cells.column_count(G.refill(m,empty))) == next_phase(Cells.column_count(m)) : Nat}:
  match empty:
    case True{}:
      %Equal.sym(U32,m,0,Clear.zero_true(m,aligned)) : {6n == next_phase(Cells.column_count(_)) : Nat}
      {==}
    case False{}: nonempty_phase(m,Cells.column_count(m),{==},aligned)

def AfterDraw(+k: Nat, drawn: Maybe<&2,G.Turn>) -> Data:
  match drawn:
    case None{}: Unit
    case Some{t}: {Cells.column_count(State.turn_bag(t)) == k : Nat}

def drawn_phase(+k: Nat, +effective: U32, +drawn: Maybe<&2,G.Turn>,
  exact: State.DrawCount(effective,drawn), phase: {A.predecessor(Cells.column_count(effective)) == k : Nat}) -> AfterDraw(k,drawn):
  match drawn:
    case None{}: Unit{}
    case Some{G.Turn{b,+m,p}}:
      Equal.trans(Nat,Cells.column_count(m),A.predecessor(Cells.column_count(effective)),k,
        Equal.cong(Nat,Nat,A.predecessor,1n+Cells.column_count(m),Cells.column_count(effective),exact),phase)

def after_draw(+x: G.State, +p: G.Piece) -> AfterDraw(next_phase(Cells.column_count(State.state_bag(x))),G.draw(x,p)):
  +m = State.state_bag(x)
  drawn_phase(next_phase(Cells.column_count(m)),G.refill(m,U32.is_zero(m)),G.draw(x,p),
    Count.draw(x,p),mask_phase(m,U32.is_zero(m),{==}))

def FailureWeight(+step: Maybe<&2,G.Outcome>, +w: Nat) -> Data:
  {loss_branch(w,y => 0n,step) == Nat.mul(loss_branch(1n,y => 0n,step),w) : Nat}

def scale_failure(+step: Maybe<&2,G.Outcome>, +w: Nat) -> FailureWeight(step,w):
  match step:
    case None{}: {==}
    case Some{G.Invalid{}}: Equal.sym(Nat,Nat.add(w,0n),w,A.add_zero(w))
    case Some{G.TopOut{}}: Equal.sym(Nat,Nat.add(w,0n),w,A.add_zero(w))
    case Some{G.Played{y,lines}}: {==}

def scale_first(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +pad: Nat, +k: Nat, +drawn: Maybe<&2,G.Turn>, phase: AfterDraw(k,drawn)) ->
  {failed_with_suffix(~D,~choose,ctx,pad,drawn) == Nat.mul(loss_branch(1n,y => 0n,V.step(~D,~choose,ctx,drawn)),prefix_count(pad,k)) : Nat}:
  match drawn:
    case None{}: {==}
    case Some{G.Turn{+b,+m,+p}}:
      %phase : {failed_with_suffix(~D,~choose,ctx,pad,Some{G.Turn{b,m,p}}) ==
        Nat.mul(loss_branch(1n,y => 0n,V.step(~D,~choose,ctx,Some{G.Turn{b,m,p}})),prefix_count(pad,_)) : Nat}
      scale_failure(V.step(~D,~choose,ctx,Some{G.Turn{b,m,p}}),prefix_count(pad,Cells.column_count(m)))

def sum_scaled(~f: G.Piece -> Nat, ~g: G.Piece -> Nat, ~w: Nat, ~each: @+p: G.Piece -> {f(p) == Nat.mul(g(p),w) : Nat}, pieces: +List<G.Piece>) ->
  {sum_terms(~f,pieces) == Nat.mul(sum_terms(~g,pieces),w) : Nat}:
  match pieces:
    case Nil{}: {==}
    case Con{+p,+rest}:
      %Equal.sym(Nat,Nat.mul(Nat.add(g(p),sum_terms(~g,rest)),w),Nat.add(Nat.mul(g(p),w),Nat.mul(sum_terms(~g,rest),w)),mul_sum(g(p),sum_terms(~g,rest),w)) :
        {sum_terms(~f,Con{p,rest}) == _ : Nat}
      add_equal(f(p),Nat.mul(g(p),w),sum_terms(~f,rest),Nat.mul(sum_terms(~g,rest),w),each(p),sum_scaled(~f,~g,~w,~each,rest))

def kept_phase(+k: Nat, +bag: U32, +out: G.Outcome, kept: State.PlayMask(bag,out),
  phase: {Cells.column_count(bag) == k : Nat}) -> LiveIn(~(y => {Cells.column_count(State.state_bag(y)) == k : Nat}),Some{out}):
  match out:
    case G.Invalid{}: Unit{}
    case G.TopOut{}: Unit{}
    case G.Played{G.State{board,+m},lines}:
      Equal.trans(Nat,Cells.column_count(m),Cells.column_count(bag),k,Equal.cong(U32,Nat,Cells.column_count,m,bag,kept),phase)

def moved_phase(+k: Nat, +t: G.Turn, move: P.AtlasMove, phase: {Cells.column_count(State.turn_bag(t)) == k : Nat}) ->
  LiveIn(~(y => {Cells.column_count(State.state_bag(y)) == k : Nat}),Some{P.play_move(t,move)}):
  match move:
    case P.AtlasMove{+r,+col}: kept_phase(k,State.turn_bag(t),G.play(t,r,col),Mask.play(t,r,col),phase)

def step_phase(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +k: Nat, +drawn: Maybe<&2,G.Turn>, phase: AfterDraw(k,drawn)) ->
  LiveIn(~(y => {Cells.column_count(State.state_bag(y)) == k : Nat}),V.step(~D,~choose,ctx,drawn)):
  match drawn:
    case None{}: Unit{}
    case Some{+t}: moved_phase(k,t,choose(ctx,t),phase)

def live_scale(~f: G.State -> Nat, ~g: G.State -> Nat, ~w: Nat, ~inside: G.State -> Data,
  ~each: @+y: G.State -> inside(y) -> {f(y) == Nat.mul(g(y),w) : Nat}, +step: Maybe<&2,G.Outcome>, member: LiveIn(~inside,step)) ->
  {loss_branch(0n,f,step) == Nat.mul(loss_branch(0n,g,step),w) : Nat}:
  match step:
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}
    case Some{G.Played{+y,lines}}: each(y,member)

def suffix_count(+pad: Nat, +i: Nat, remaining: Nat) -> Nat:
  prefix_count(pad,phase_after(1n+i,remaining))

def align_scale(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~pad: Nat, +i: Nat, +ctx: D, +x: G.State, +k: Nat,
  phase: {Cells.column_count(State.state_bag(x)) == k : Nat},
  local: {extended_loss(~D,~choose,~pad,i,ctx,x) == Nat.mul(loss_count(~D,~choose,i,ctx,x),suffix_count(pad,i,Cells.column_count(State.state_bag(x)))) : Nat}) ->
  {extended_loss(~D,~choose,~pad,i,ctx,x) == Nat.mul(loss_count(~D,~choose,i,ctx,x),suffix_count(pad,i,k)) : Nat}:
  %phase : {extended_loss(~D,~choose,~pad,i,ctx,x) == Nat.mul(loss_count(~D,~choose,i,ctx,x),suffix_count(pad,i,_)) : Nat}
  local

def extended_scale(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~pad: Nat, +i: Nat, +ctx: D, +x: G.State) ->
  {extended_loss(~D,~choose,~pad,i,ctx,x) == Nat.mul(loss_count(~D,~choose,i,ctx,x),suffix_count(pad,i,Cells.column_count(State.state_bag(x)))) : Nat}:
  match i:
    case 0n:
      +k = next_phase(Cells.column_count(State.state_bag(x)))
      sum_scaled(~(p => failed_with_suffix(~D,~choose,ctx,pad,G.draw(x,p))),
        ~(p => loss_branch(1n,y => 0n,V.step(~D,~choose,ctx,G.draw(x,p)))),~prefix_count(pad,k),
        ~(p => scale_first(~D,~choose,ctx,pad,k,G.draw(x,p),after_draw(x,p))),G.pieces())
    case 1n++n:
      +k = next_phase(Cells.column_count(State.state_bag(x)))
      +w = suffix_count(pad,n,k)
      sum_scaled(~(p => loss_branch(0n,y => extended_loss(~D,~choose,~pad,n,ctx,y),V.step(~D,~choose,ctx,G.draw(x,p)))),
        ~(p => loss_branch(0n,y => loss_count(~D,~choose,n,ctx,y),V.step(~D,~choose,ctx,G.draw(x,p)))),~w,
        ~(p => live_scale(~(y => extended_loss(~D,~choose,~pad,n,ctx,y)),~(y => loss_count(~D,~choose,n,ctx,y)),~w,
          ~(y => {Cells.column_count(State.state_bag(y)) == k : Nat}),~(y => phase => align_scale(~D,~choose,~pad,n,ctx,y,k,phase,
              extended_scale(~D,~choose,~pad,n,ctx,y))),V.step(~D,~choose,ctx,G.draw(x,p)),
          step_phase(~D,~choose,ctx,k,G.draw(x,p),after_draw(x,p)))),G.pieces())

def times_one(n: Nat) -> {n == Nat.mul(n,1n) : Nat}:
  match n:
    case 0n: {==}
    case 1n++k: Equal.cong(Nat,Nat,j => 1n+j,k,Nat.mul(k,1n),times_one(k))

def padded_scale(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +pad: Nat, +i: Nat, +ctx: D, +x: G.State) ->
  {padded_loss(~D,~choose,pad,i,ctx,x) == Nat.mul(loss_count(~D,~choose,i,ctx,x),suffix_count(pad,i,Cells.column_count(State.state_bag(x)))) : Nat}:
  match pad:
    case 0n: times_one(loss_count(~D,~choose,i,ctx,x))
    case 1n++k: extended_scale(~D,~choose,~(1n+k),i,ctx,x)

# Guarantees: moving an existing piece coefficient to a longer common horizon multiplies its first-loss numerator and its legal-input denominator by the same suffix count.
law first_loss_taylor_normalization:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +x: G.State
  for +i: Nat
  for +pad: Nat
  {padded_loss(~D,~choose,pad,i,ctx,x) == Nat.mul(loss_count(~D,~choose,i,ctx,x),suffix_count(pad,i,Cells.column_count(State.state_bag(x)))) : Nat} &
  {prefix_count(Nat.add(1n+i,pad),Cells.column_count(State.state_bag(x))) ==
   Nat.mul(prefix_count(1n+i,Cells.column_count(State.state_bag(x))),suffix_count(pad,i,Cells.column_count(State.state_bag(x)))) : Nat}
def first_loss_taylor_normalization(D,choose,ctx,x,i,pad):
  +k = Cells.column_count(State.state_bag(x))
  (padded_scale(~D,~choose,pad,i,ctx,x),Equal.sym(Nat,Nat.mul(prefix_count(1n+i,k),suffix_count(pad,i,k)),prefix_count(Nat.add(1n+i,pad),k),
    first_loss_prefix_extension(1n+i,pad,k)))

# 9. A statewise relation certifies every later Taylor coefficient
def Identity(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~left: Nat -> Nat, ~right: Nat -> Nat,
  +width: Nat, +offset: Nat, +ctx: D, +x: G.State) -> Data:
  {combination(~D,~choose,~left,width,offset,ctx,x) == combination(~D,~choose,~right,width,offset,ctx,x) : Nat}

# Guarantees: a single fixed homogeneous relation on the initial coefficient window throughout a live-closed domain holds at every later piece offset in that domain.
law first_loss_taylor_recurrence:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~ctx: D
  for ~inside: G.State -> Data
  for ~closed: Closed(~D,~choose,~ctx,~inside)
  for ~left: Nat -> Nat
  for ~right: Nat -> Nat
  for ~width: Nat
  for ~base: @+y: G.State -> inside(y) -> Identity(~D,~choose,~left,~right,width,0n,ctx,y)
  for +offset: Nat
  for +x: G.State
  for +member: inside(x)
  Identity(~D,~choose,~left,~right,width,offset,ctx,x)
def first_loss_taylor_recurrence(D,choose,ctx,inside,closed,left,right,width,base,offset,x,member):
  match offset:
    case 0n: base(x,member)
    case 1n++n:
      %shift_combination(~D,~choose,~left,width,n,ctx,x) :
        {_ == combination(~D,~choose,~right,width,1n+n,ctx,x) : Nat}
      %shift_combination(~D,~choose,~right,width,n,ctx,x) :
        {turn(~D,~choose,~(y => combination(~D,~choose,~left,width,n,ctx,y)),ctx,0n,x) == _ : Nat}
      same_sum(~(p => loss_branch(0n,y => combination(~D,~choose,~left,width,n,ctx,y),V.step(~D,~choose,ctx,G.draw(x,p)))),
        ~(p => loss_branch(0n,y => combination(~D,~choose,~right,width,n,ctx,y),V.step(~D,~choose,ctx,G.draw(x,p)))),
        ~(p => live_equal(~inside,~(y => combination(~D,~choose,~left,width,n,ctx,y)),~(y => combination(~D,~choose,~right,width,n,ctx,y)),
          ~(y => m => first_loss_taylor_recurrence(~D,~choose,~ctx,~inside,~closed,~left,~right,~width,~base,n,y,m)),
          V.step(~D,~choose,ctx,G.draw(x,p)),closed(x,member,p))),G.pieces())

# A zero loss count remains zero on the common horizon by normalization.
def extended_zero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~pad: Nat, +i: Nat, +ctx: D, +x: G.State,
  zero: {loss_count(~D,~choose,i,ctx,x) == 0n : Nat}) -> {extended_loss(~D,~choose,~pad,i,ctx,x) == 0n : Nat}:
  +w = suffix_count(pad,i,Cells.column_count(State.state_bag(x)))
  Equal.trans(Nat,extended_loss(~D,~choose,~pad,i,ctx,x),Nat.mul(loss_count(~D,~choose,i,ctx,x),w),0n,
    extended_scale(~D,~choose,~pad,i,ctx,x),Equal.cong(Nat,Nat,v => Nat.mul(v,w),loss_count(~D,~choose,i,ctx,x),0n,zero))

def newest_after(width: Nat, +i: Nat) -> Nat:
  match width:
    case 0n: i
    case 1n+w: newest_after(w,1n+i)

def newest_index(width: Nat, +i: Nat) -> {newest_after(width,i) == Nat.add(width,i) : Nat}:
  match width:
    case 0n: {==}
    case 1n++w: Equal.trans(Nat,newest_after(w,1n+i),Nat.add(w,1n+i),1n+Nat.add(w,i),newest_index(w,1n+i),A.add_succ(w,i))

def only_newest(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~ctx: D, ~weights: Nat -> Nat, +width: Nat, +i: Nat,
  window: ZeroWindow(~(j => NewGameZero(~D,~choose,ctx,j)),width,i)) ->
  {combination(~D,~choose,~weights,width,i,ctx,G.init()) == Nat.mul(loss_count(~D,~choose,newest_after(width,i),ctx,G.init()),weights(0n)) : Nat}:
  match width:
    case 0n: {==}
    case 1n++w:
      (z,rest) = window
      %Equal.sym(Nat,extended_loss(~D,~choose,~(1n+w),i,ctx,G.init()),0n,extended_zero(~D,~choose,~(1n+w),i,ctx,G.init(),z)) :
        {Nat.add(Nat.mul(_,weights(1n+w)),combination(~D,~choose,~weights,w,1n+i,ctx,G.init())) == Nat.mul(loss_count(~D,~choose,newest_after(w,1n+i),ctx,G.init()),weights(0n)) : Nat}
      only_newest(~D,~choose,~ctx,~weights,w,1n+i,rest)

# The newest term has positive integer multiplier lead+1 on the left and
# zero on the right. All older weights on either side are unrestricted.
def with_lead(~older: Nat -> Nat, +leading: Nat, lag: Nat) -> Nat:
  match lag:
    case 0n: leading
    case 1n+k: older(k)

def times_zero(n: Nat) -> {Nat.mul(n,0n) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n+k: times_zero(k)

def clear_lead(+v: Nat, +lead: Nat, same: {Nat.mul(v,1n+lead) == Nat.mul(v,0n) : Nat}) -> {v == 0n : Nat}:
  match v:
    case 0n: {==}
    case 1n++k:
      Empty.absurd({1n+k == 0n : Nat},impossible_zero(Nat.add(lead,Nat.mul(k,1n+lead)),
        Equal.trans(Nat,1n+Nat.add(lead,Nat.mul(k,1n+lead)),Nat.mul(k,0n),0n,same,times_zero(k))))

def window_from_identity(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~ctx: D, ~left: Nat -> Nat, ~right: Nat -> Nat, ~lead: Nat,
  +width: Nat, +i: Nat, +window: ZeroWindow(~(j => NewGameZero(~D,~choose,ctx,j)),width,i),
  relation: Identity(~D,~choose,~(k => with_lead(~left,1n+lead,k)),~(k => with_lead(~right,0n,k)),width,i,ctx,G.init())) ->
  NewGameZero(~D,~choose,ctx,Nat.add(width,i)):
  %newest_index(width,i) : NewGameZero(~D,~choose,ctx,_)
  +v = loss_count(~D,~choose,newest_after(width,i),ctx,G.init())
  clear_lead(v,lead,Equal.trans(Nat,Nat.mul(v,1n+lead),combination(~D,~choose,~(k => with_lead(~left,1n+lead,k)),width,i,ctx,G.init()),Nat.mul(v,0n),
    Equal.sym(Nat,combination(~D,~choose,~(k => with_lead(~left,1n+lead,k)),width,i,ctx,G.init()),Nat.mul(v,1n+lead),
      only_newest(~D,~choose,~ctx,~(k => with_lead(~left,1n+lead,k)),width,i,window)),
    Equal.trans(Nat,combination(~D,~choose,~(k => with_lead(~left,1n+lead,k)),width,i,ctx,G.init()),combination(~D,~choose,~(k => with_lead(~right,0n,k)),width,i,ctx,G.init()),Nat.mul(v,0n),
      relation,only_newest(~D,~choose,~ctx,~(k => with_lead(~right,0n,k)),width,i,window))))

# Guarantees: a single fixed order-d identity on a live-closed domain containing the new game and d initial zero counts certify every legal prefix under the same online policy.
law first_loss_taylor_survives:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~ctx: D
  for ~inside: G.State -> Data
  for ~closed: Closed(~D,~choose,~ctx,~inside)
  for ~entry: inside(G.init())
  for ~left: Nat -> Nat
  for ~right: Nat -> Nat
  for ~lead: Nat
  for ~w: Nat
  for ~base: @+y: G.State -> inside(y) -> Identity(~D,~choose,~(k => with_lead(~left,1n+lead,k)),~(k => with_lead(~right,0n,k)),1n+w,0n,ctx,y)
  for +initial: ZeroWindow(~(j => NewGameZero(~D,~choose,ctx,j)),1n+w,0n)
  for pieces: +List<G.Piece>
  {V.run(~D,~choose,ctx,pieces)(G.init()) == True{} : Bool}
def first_loss_taylor_survives(D,choose,ctx,inside,closed,entry,left,right,lead,w,base,initial,pieces):
  first_loss_finite_certificate(~D,~choose,~ctx,~w,~(i => win => window_from_identity(~D,~choose,~ctx,~left,~right,~lead,1n+w,i,win,
    first_loss_taylor_recurrence(~D,~choose,~ctx,~inside,~closed,~(k => with_lead(~left,1n+lead,k)),~(k => with_lead(~right,0n,k)),~(1n+w),~base,i,G.init(),entry))),initial,pieces)

# The O/I fixture first loses with probability 1/2 on either of its first
# two turns. Clearing to a three-draw horizon yields 7/14 each; the extra
# factor seven is the refill. A one-state fit p2=p1 fails one shift later.
# Guarantees: on the two-piece fixture the common-horizon first-loss counts are 7, 7, 0 and the one-step fit fails at the next offset.
law first_loss_taylor_spurious_fit:
  {padded_loss(~Unit,~example_move,2n,0n,Unit{},two_piece_stack()) == 7n : Nat} &
  {padded_loss(~Unit,~example_move,1n,1n,Unit{},two_piece_stack()) == 7n : Nat} &
  Identity(~Unit,~example_move,~(k => with_lead(~(j => 0n),1n,k)),~(k => with_lead(~(j => 1n),0n,k)),1n,0n,Unit{},two_piece_stack()) &
  {Nat.is_eq(combination(~Unit,~example_move,~(k => with_lead(~(j => 0n),1n,k)),1n,1n,Unit{},two_piece_stack()),
    combination(~Unit,~example_move,~(k => with_lead(~(j => 1n),0n,k)),1n,1n,Unit{},two_piece_stack())) == False{} : Bool}
def first_loss_taylor_spurious_fit():
  ({==},{==},{==},{==})

# 10. Finding d without listing every board
# For a fixed memoryless policy with N reachable live states, T acts linearly
# on N rational coordinates. Cayley-Hamilton gives d <= N, using the row
# weights of the canonical uniform draws. If the earliest losing prefix has
# length L, any homogeneous recurrence valid from p_1 must have d >= L.
# A delayed first loss can agree with the all-zero series for many turns.
# A finite run of zeros or a recurrence fitted to those terms supplies no
# proof of 'extend'. A projected feature identity on all relevant states does.
# A winning policy has the all-zero sequence, which itself fits order one.
# Guessing that recurrence assumes the desired result. The useful bound is
# one proved independently from move geometry or a verified state partition.
#
# At a fresh bag boundary group seven turns into one operator B. Define
# b(x) as the probability of losing anywhere in this bag. B f(x) sums f(y)
# over surviving orders and divides by all 5,040 orders. Each surviving order
# counts once, including when several reach the same board. Each move uses
# only the visible prefix. The coefficients b, B b, B^2 b, ... now index bags.
# Their zero criterion is identical. Their recurrence order can differ.
#
# A sufficient certificate uses r features phi_i on a proved invariant domain:
# express b as a linear combination of the phi_i, and prove that B phi_i is
# in their span for every i. The resulting r-dimensional operator gives d <= r.
# A concrete special case partitions boundary boards into r classes. For any
# two boards in a class, prove equal counts of first-bag loss orders and equal
# counts of surviving orders into EACH target class. This lets one average
# per class replace an enumeration of exact boards after the quotient is proved.
# A shortest loss path cannot repeat a live pre-draw state. Removing the loop
# would preserve all later legal draws, moves and the final loss under F.
#
# Occupied cells advance by 28 modulo 10 per bag (four per piece, ten per
# cleared row), hence five residues from empty. This constrains destinations.
# It leaves geometric failures and within-phase behavior open. Reflection
# merges a pair only with a proof that the policy and its tie-break respect it,
# or another proof that the outcome counts agree. A nonzero r-by-r minor of
# the Hankel matrix H[i,j] = p_(i+j+1)(x0), with i,j >= 0, proves d >= r.
# An upper bound needs a proof beyond the sampled terms.
# See Proofs/BoundaryReturnPeriod.bend and
# Proofs/MirrorLayers.bend for related structural laws.
#
# Complete bag orders. At the last draw, each surviving order contributes its
# live endpoint weight. An earlier failure contributes once per ordering of
# the unseen suffix. With k pieces still unseen, prefix_count(k,k) = k!.
# The partial-bag fold requires 'remaining' to equal the number of draws left
# until refill. The public boundary operation below establishes this at entry.
def bag_order_sum(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~endpoint: D -> G.State -> Nat,
  remaining: Nat, +failed: Nat, +ctx: D, state: G.State) -> Nat:
  match remaining:
    case 0n: endpoint(ctx,state)
    case 1n++n:
      sum_draws(~D,~choose,~(c => y => bag_order_sum(~D,~choose,~endpoint,n,failed,c,y)),
        ctx,Nat.mul(failed,prefix_count(n,n)),state)

# Use failed=1 and endpoint=0 for the first-bag loss numerator. Use failed=0
# and a class indicator for endpoint to count surviving orders into that
# class. Division by 7! gives b or B applied to that indicator, respectively.
def boundary_order_sum(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~endpoint: D -> G.State -> Nat,
  failed: Nat, ctx: D, board: G.Board) -> Nat:
  bag_order_sum(~D,~choose,~endpoint,G.piece_count(),failed,ctx,G.State{board,0})

# Guarantees: both orders of the O/I suffix fail, with no live endpoint. A first-draw failure with two unseen pieces has two completions.
law first_loss_bag_completions:
  {bag_order_sum(~Unit,~example_move,~(c => y => 0n),2n,1n,Unit{},two_piece_stack()) == 2n : Nat} &
  {bag_order_sum(~Unit,~example_move,~(c => y => 1n),2n,0n,Unit{},two_piece_stack()) == 0n : Nat} &
  {prefix_count(2n,2n) == 2n : Nat}
def first_loss_bag_completions():
  ({==},{==},{==})

# Use a policy that always selects the first column outside the board as a
# denominator control. Every first reveal fails, leaving 6! completions.
def outside_board(ctx: Unit, turn: G.Turn) -> P.AtlasMove:
  P.AtlasMove{G.R0{},G.cols()}

# Guarantees: immediate failure from an empty board counts all 5,040 bag orders and leaves no surviving endpoint.
law first_loss_whole_bag:
  {boundary_order_sum(~Unit,~outside_board,~(c => y => 0n),1n,Unit{},G.empty()) == 5040n : Nat} &
  {boundary_order_sum(~Unit,~outside_board,~(c => y => 1n),0n,Unit{},G.empty()) == 0n : Nat}
def first_loss_whole_bag():
  ({==},{==})

# Equal population alone cannot classify loss for an arbitrary online policy.
# Put twenty occupied cells in one extreme column. At the left wall a policy
# dropping every piece there tops out on each first reveal. At the right wall
# the very same policy completes at least one whole bag. Both masks are fresh.
def wall_drop(ctx: Unit, turn: G.Turn) -> P.AtlasMove:
  P.AtlasMove{G.R0{},0n}

# 1048575 has exactly the twenty playable bits set in one column.
def full_wall(left: Bool) -> G.Board:
  match left:
    case True{}: G.Board{1048575,0,0,0,0,0,0,0,0,0}
    case False{}: G.Board{0,0,0,0,0,0,0,0,0,1048575}

# Guarantees: two fresh-bag boards of equal population have different loss counts, and the right-wall board survives a whole legal bag.
law first_loss_population_collision:
  {Cells.total(full_wall(True{})) == Cells.total(full_wall(False{})) : Nat} &
  {loss_count(~Unit,~wall_drop,0n,Unit{},G.State{full_wall(True{}),0}) == 7n : Nat} &
  {loss_count(~Unit,~wall_drop,0n,Unit{},G.State{full_wall(False{}),0}) == 0n : Nat} &
  {V.run(~Unit,~wall_drop,Unit{},G.pieces())(G.State{full_wall(False{}),0}) == True{} : Bool}
def first_loss_population_collision():
  ({==},{==},{==},{==})

# The left board therefore has first-bag loss probability 1. The explicit
# surviving order makes the right board's probability at most 5039/5040.
# A class defined only by population (or its residue) cannot preserve b on a
# domain containing this pair for wall_drop. A smaller reachable domain or a
# different policy would require its own check.

# 11. Research TODOs, in dependency order
# first_loss_taylor_normalization checks common-horizon scaling across refills.
# TODO (sample space): count all legal mixed-radix prefixes from every valid
# mask and bridge the uniform independent-bag measure to the formal series.
# BagLossSeries proves the integer bag decomposition at every bag index and
# both implications between zero bag losses and survival of every legal prefix.
# BagLossMass proves mass conservation for every policy and starting board.
# FirstLossClasses proves exact aggregation for one-piece loss and destination
# fractions. Its reachable wall-drop example refutes the bag-mask/height key.
# TODO (small order): find a compact partition or feature basis for a candidate
# survival policy. For a partition, try to
# refute it by finding two in-domain boards of one class with different exact
# outcome counts. If none are found, prove the identities on the whole domain,
# including entry, refill, intermediate losses and any mirror convention.
# TODO (certificate): supply the statewise identity, entry/closure and initial
# zero window for one concrete online policy to first_loss_taylor_survives.
# For an identity
# indexed by the whole-bag operator use BagLossSeries.bag_loss_boundary_certificate.
# TODO (root witness): compile the certified online moves to ReturnBank rows
# and an entry tree. Show that Bank.run and V.run agree on all legal prefixes
# from G.init(). Those concrete witnesses inhabit ReturnBranches.InfinitePlay().
#
# A simulator can estimate each p_n or G_x(z). Independent stopping after a
# successful move with probability 1-z estimates G_x(z)/z for 0 < z < 1.
# A scalar model can learn to predict this first-loss target, or a stochastic
# policy can optimize its expectation in simulation. Freeze the resulting
# deterministic move rule and tie-break before computing its coefficients.
# Any training cap on board height or holes is a search choice. The certificate
# above applies to the standard game and needs legal moves on every reveal.
