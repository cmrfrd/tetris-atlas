# 18. Grouping first losses into whole bags
# For a fixed online policy, a bag numerator counts complete input orders first
# failing in that bag. A first loss on its jth turn leaves (7-j)! possible
# completions. Each surviving order reaches an exact board and bag mask.
#
# bag_loss_decomposition keeps arbitrary endpoint weights. bag_loss_coefficients
# gives the first-loss numerators. bag_loss_zero_survives and its converse use
# G.init(), including the first full mask and every subsequent automatic refill.
# bag_loss_finite_certificate accepts a recurrence on these bag observations.
# The general block proofs specialize to width=7 or width_minus_one=6.
# Delays count successful placements. Bag and turn indices here start at zero.
import Base
import ./Arithmetic.bend as A
import ./FirstLossSeries.bend as S
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V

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
  {S.sum_terms(~f,pieces) == Nat.add(Nat.mul(S.sum_terms(~l,pieces),w),S.sum_terms(~h,pieces)) : Nat}:
  match pieces:
    case Nil{}: {==}
    case Con{+p,+rest}:
      +ls = S.sum_terms(~l,rest)
      +hs = S.sum_terms(~h,rest)
      %Equal.sym(Nat,Nat.mul(Nat.add(l(p),ls),w),Nat.add(Nat.mul(l(p),w),Nat.mul(ls,w)),mul_sum(l(p),ls,w)) :
        {S.sum_terms(~f,Con{p,rest}) == Nat.add(_,Nat.add(h(p),hs)) : Nat}
      Equal.trans(Nat,S.sum_terms(~f,Con{p,rest}),
        Nat.add(Nat.add(Nat.mul(l(p),w),h(p)),Nat.add(Nat.mul(ls,w),hs)),
        Nat.add(Nat.add(Nat.mul(l(p),w),Nat.mul(ls,w)),Nat.add(h(p),hs)),
        add_equal(f(p),Nat.add(Nat.mul(l(p),w),h(p)),S.sum_terms(~f,rest),Nat.add(Nat.mul(ls,w),hs),
          each(p),sum_linear(~f,~l,~h,~w,~each,rest)),
        A.regroup(Nat.mul(l(p),w),h(p),Nat.mul(ls,w),hs))

def branch_linear(~f: G.State -> Nat, ~l: G.State -> Nat, ~h: G.State -> Nat, ~w: Nat,
  ~each: @+y: G.State -> {f(y) == Nat.add(Nat.mul(l(y),w),h(y)) : Nat},
  +a: Nat, +b: Nat, +c: Nat, failure: {a == Nat.add(Nat.mul(b,w),c) : Nat}, step: Maybe<&2,G.Outcome>) ->
  {S.loss_branch(a,f,step) == Nat.add(Nat.mul(S.loss_branch(b,l,step),w),S.loss_branch(c,h,step)) : Nat}:
  match step:
    case None{}: {==}
    case Some{G.Invalid{}}: failure
    case Some{G.TopOut{}}: failure
    case Some{G.Played{state,lines}}: each(state)

def turn(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~h: G.State -> Nat, +ctx: D, failed: Nat, x: G.State) -> Nat:
  S.sum_draws(~D,~choose,~(c => y => h(y)),ctx,failed,x)

def turn_linear(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~f: G.State -> Nat, ~l: G.State -> Nat,
  ~h: G.State -> Nat, ~w: Nat, ~each: @+y: G.State -> {f(y) == Nat.add(Nat.mul(l(y),w),h(y)) : Nat},
  +ctx: D, +a: Nat, +b: Nat, +c: Nat, failure: {a == Nat.add(Nat.mul(b,w),c) : Nat}, +x: G.State) ->
  {turn(~D,~choose,~f,ctx,a,x) == Nat.add(Nat.mul(turn(~D,~choose,~l,ctx,b,x),w),turn(~D,~choose,~h,ctx,c,x)) : Nat}:
  sum_linear(~(p => S.loss_branch(a,f,V.step(~D,~choose,ctx,G.draw(x,p)))),
    ~(p => S.loss_branch(b,l,V.step(~D,~choose,ctx,G.draw(x,p)))),
    ~(p => S.loss_branch(c,h,V.step(~D,~choose,ctx,G.draw(x,p)))),~w,
    ~(p => branch_linear(~f,~l,~h,~w,~each,a,b,c,failure,V.step(~D,~choose,ctx,G.draw(x,p)))),G.pieces())

# Apply an observation after exactly delay successful placements. An earlier
# failure has zero weight. The exact state, including its bag, reaches h.
def live_after(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~h: D -> G.State -> Nat,
  delay: Nat, +ctx: D, x: G.State) -> Nat:
  match delay:
    case 0n: h(ctx,x)
    case 1n+n: S.sum_draws(~D,~choose,~(c => y => live_after(~D,~choose,~h,n,c,y)),ctx,0n,x)

def observed(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~h: D -> G.State -> Nat,
  delay: Nat, remaining: Nat, +ctx: D, x: G.State) -> Nat:
  live_after(~D,~choose,~(c => y => S.bag_order_sum(~D,~choose,~h,remaining,1n,c,y)),delay,ctx,x)

def completions(+n: Nat) -> Nat:
  S.prefix_count(n,n)

# Remove the first potential loss from a bag. The delay lets the induction
# move the same identity backward through any number of successful draws.
def peel(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~h: D -> G.State -> Nat,
  delay: Nat, +n: Nat, +ctx: D, +x: G.State) ->
  {observed(~D,~choose,~h,delay,1n+n,ctx,x) ==
    Nat.add(Nat.mul(S.loss_count(~D,~choose,delay,ctx,x),completions(n)),
      observed(~D,~choose,~h,1n+delay,n,ctx,x)) : Nat}:
  match delay:
    case 0n:
      turn_linear(~D,~choose,~(y => S.bag_order_sum(~D,~choose,~h,n,1n,ctx,y)),~(y => 0n),
        ~(y => S.bag_order_sum(~D,~choose,~h,n,1n,ctx,y)),~completions(n),~(y => {==}),
        ctx,Nat.mul(1n,completions(n)),1n,0n,
        Equal.sym(Nat,Nat.add(Nat.mul(1n,completions(n)),0n),Nat.mul(1n,completions(n)),A.add_zero(Nat.mul(1n,completions(n)))),x)
    case 1n++i:
      turn_linear(~D,~choose,~(y => observed(~D,~choose,~h,i,1n+n,ctx,y)),
        ~(y => S.loss_count(~D,~choose,i,ctx,y)),~(y => observed(~D,~choose,~h,1n+i,n,ctx,y)),
        ~completions(n),~(y => peel(~D,~choose,~h,i,n,ctx,y)),ctx,0n,0n,0n,{==},x)

# j is zero-based. A first failure at offset j has (remaining - 1)!
# completions when starting with that many draws (including this one) left in the bag.
def weighted_losses(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, remaining: Nat, +j: Nat, +ctx: D, +x: G.State) -> Nat:
  match remaining:
    case 0n: 0n
    case 1n++n:
      Nat.add(Nat.mul(S.loss_count(~D,~choose,j,ctx,x),completions(n)),weighted_losses(~D,~choose,n,1n+j,ctx,x))

# The final endpoint weight follows exactly as many steps as the bag sweep.
def end_offset(remaining: Nat, j: Nat) -> Nat:
  match remaining:
    case 0n: j
    case 1n+n: end_offset(n,1n+j)

# Guarantees: for every delay, the bag fold equals the factorial-weighted first losses plus the weight of every surviving endpoint.
law bag_loss_decomposition:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~h: D -> G.State -> Nat
  for +remaining: Nat
  for +delay: Nat
  for +ctx: D
  for +x: G.State
  {observed(~D,~choose,~h,delay,remaining,ctx,x) ==
    Nat.add(weighted_losses(~D,~choose,remaining,delay,ctx,x),
      live_after(~D,~choose,~h,end_offset(remaining,delay),ctx,x)) : Nat}
def bag_loss_decomposition(D,choose,h,remaining,delay,ctx,x):
  match remaining:
    case 0n:
      # The empty bag fold evaluates h at the endpoint.
      {==}
    case 1n++n:
      +w = Nat.mul(S.loss_count(~D,~choose,delay,ctx,x),completions(n))
      +later = weighted_losses(~D,~choose,n,1n+delay,ctx,x)
      +end = live_after(~D,~choose,~h,end_offset(n,1n+delay),ctx,x)
      Equal.trans(Nat,observed(~D,~choose,~h,delay,1n+n,ctx,x),Nat.add(w,observed(~D,~choose,~h,1n+delay,n,ctx,x)),
        Nat.add(Nat.add(w,later),end),peel(~D,~choose,~h,delay,n,ctx,x),
        Equal.trans(Nat,Nat.add(w,observed(~D,~choose,~h,1n+delay,n,ctx,x)),Nat.add(w,Nat.add(later,end)),Nat.add(Nat.add(w,later),end),
          Equal.cong(Nat,Nat,v => Nat.add(w,v),observed(~D,~choose,~h,1n+delay,n,ctx,x),Nat.add(later,end),
            bag_loss_decomposition(~D,~choose,~h,n,1n+delay,ctx,x)),Equal.sym(Nat,Nat.add(Nat.add(w,later),end),Nat.add(w,Nat.add(later,end)),A.add_assoc(w,later,end))))

def live_branch_zero(~h: G.State -> Nat, ~zero: @+y: G.State -> {h(y) == 0n : Nat}, step: Maybe<&2,G.Outcome>) ->
  {S.loss_branch(0n,h,step) == 0n : Nat}:
  match step:
    case Some{G.Played{y,lines}}: zero(y)
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}

def live_zero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, delay: Nat, +ctx: D, +x: G.State) ->
  {live_after(~D,~choose,~(c => y => 0n),delay,ctx,x) == 0n : Nat}:
  match delay:
    case 0n: {==}
    case 1n++n:
      S.terms_vanish(~(p => S.loss_branch(0n,y => live_after(~D,~choose,~(c => z => 0n),n,ctx,y),
          V.step(~D,~choose,ctx,G.draw(x,p)))),
        ~(p => live_branch_zero(~(y => live_after(~D,~choose,~(c => z => 0n),n,ctx,y)),
          ~(y => live_zero(~D,~choose,n,ctx,y)),V.step(~D,~choose,ctx,G.draw(x,p)))),G.pieces())

def blocks_start(+width: Nat, bag: Nat) -> Nat:
  match bag:
    case 0n: 0n
    case 1n+b: Nat.add(width,blocks_start(width,b))

# The first bag has index zero. Its seven coefficients start at offset zero.
def start(bag: Nat) -> Nat:
  blocks_start(G.piece_count(),bag)

def bag_loss(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, bag: Nat, ctx: D, x: G.State) -> Nat:
  observed(~D,~choose,~(c => y => 0n),start(bag),G.piece_count(),ctx,x)

def coefficients_at(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +k: Nat, +j: Nat, +ctx: D, +x: G.State) ->
  {observed(~D,~choose,~(c => y => 0n),j,k,ctx,x) == weighted_losses(~D,~choose,k,j,ctx,x) : Nat}:
  +sum = weighted_losses(~D,~choose,k,j,ctx,x)
  +end = end_offset(k,j)
  Equal.trans(Nat,observed(~D,~choose,~(c => y => 0n),j,k,ctx,x),Nat.add(sum,live_after(~D,~choose,~(c => y => 0n),end,ctx,x)),sum,
    bag_loss_decomposition(~D,~choose,~(c => y => 0n),k,j,ctx,x),
    Equal.trans(Nat,Nat.add(sum,live_after(~D,~choose,~(c => y => 0n),end,ctx,x)),Nat.add(sum,0n),sum,
      Equal.cong(Nat,Nat,v => Nat.add(sum,v),live_after(~D,~choose,~(c => y => 0n),end,ctx,x),0n,
        live_zero(~D,~choose,end,ctx,x)),A.add_zero(sum)))

# Guarantees: each block equals its weighted first-loss counts. For a bag use width seven, with weights 720, 120, 24, 6, 2, 1, 1.
law bag_loss_coefficients:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +width: Nat
  for +bag: Nat
  for +ctx: D
  for +x: G.State
  {observed(~D,~choose,~(c => y => 0n),blocks_start(width,bag),width,ctx,x) ==
    weighted_losses(~D,~choose,width,blocks_start(width,bag),ctx,x) : Nat}
def bag_loss_coefficients(D,choose,width,bag,ctx,x):
  coefficients_at(~D,~choose,width,blocks_start(width,bag),ctx,x)

def left_zero(+a: Nat, +b: Nat, zero: {Nat.add(a,b) == 0n : Nat}) -> {a == 0n : Nat}:
  match a:
    case 0n: {==}
    case 1n+k: Empty.absurd({1n+k == 0n : Nat},S.impossible_zero(Nat.add(k,b),zero))

def prefix_nonzero(+turns: Nat, +remaining: Nat, zero: {S.prefix_count(turns,remaining) == 0n : Nat}) -> Empty:
  match turns remaining:
    case 0n _: S.impossible_zero(0n,zero)
    case 1n++n 0n:
      bad = left_zero(S.prefix_count(n,6n),Nat.mul(6n,S.prefix_count(n,6n)),zero)
      prefix_nonzero(n,6n,bad)
    case 1n++n 1n++k:
      bad = left_zero(S.prefix_count(n,k),Nat.mul(k,S.prefix_count(n,k)),zero)
      prefix_nonzero(n,k,bad)

def unweight(+a: Nat, +n: Nat, zero: {Nat.mul(a,completions(n)) == 0n : Nat}) -> {a == 0n : Nat}:
  match a:
    case 0n: {==}
    case 1n++k:
      bad = left_zero(completions(n),Nat.mul(k,completions(n)),zero)
      Empty.absurd({1n+k == 0n : Nat},prefix_nonzero(n,n,bad))

def Zero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ctx: D, x: G.State, i: Nat) -> Data:
  {S.loss_count(~D,~choose,i,ctx,x) == 0n : Nat}

def window_cons(~Z: Nat -> Data, +n: Nat, +j: Nat, +a: Nat, +rest: Nat,
  parts: {Nat.mul(a,completions(n)) == 0n : Nat} & {rest == 0n : Nat},
  head: {a == 0n : Nat} -> Z(j), tail: {rest == 0n : Nat} -> S.ZeroWindow(~Z,n,1n+j)) -> S.ZeroWindow(~Z,1n+n,j):
  (first,last) = parts
  (head(unweight(a,n,first)),tail(last))

def window_from_sum(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +width: Nat, +j: Nat, +ctx: D, +x: G.State,
  zero: {weighted_losses(~D,~choose,width,j,ctx,x) == 0n : Nat}) -> S.ZeroWindow(~(i => Zero(~D,~choose,ctx,x,i)),width,j):
  match width:
    case 0n: Unit{}
    case 1n++n:
      +a = S.loss_count(~D,~choose,j,ctx,x)
      window_cons(~(i => Zero(~D,~choose,ctx,x,i)),n,j,a,weighted_losses(~D,~choose,n,1n+j,ctx,x),
        S.split_zero(Nat.mul(a,completions(n)),weighted_losses(~D,~choose,n,1n+j,ctx,x),zero),
        eq => eq,tail => window_from_sum(~D,~choose,n,1n+j,ctx,x,tail))

def sum_from_zeros(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~ctx: D, ~x: G.State,
  ~zero: S.AllCountsZero(~D,~choose,ctx,x), width: Nat, +j: Nat) -> {weighted_losses(~D,~choose,width,j,ctx,x) == 0n : Nat}:
  match width:
    case 0n: {==}
    case 1n++n:
      %Equal.sym(Nat,S.loss_count(~D,~choose,j,ctx,x),0n,zero(j)) :
        {Nat.add(Nat.mul(_,completions(n)),weighted_losses(~D,~choose,n,1n+j,ctx,x)) == 0n : Nat}
      sum_from_zeros(~D,~choose,~ctx,~x,~zero,n,1n+j)

# Cover every offset using adjacent nonempty windows. 'rest' counts the
# entries after the current head. 'aligned' locates the next boundary.
def walk(~Z: Nat -> Data, ~w: Nat, ~windows: @+b: Nat -> S.ZeroWindow(~Z,1n+w,blocks_start(1n+w,b)),
  n: Nat, +rest: Nat, +j: Nat, +b: Nat, window: S.ZeroWindow(~Z,1n+rest,j),
  aligned: {1n+Nat.add(rest,j) == blocks_start(1n+w,1n+b) : Nat}) -> Z(Nat.add(n,j)):
  match n rest:
    case 0n r: S.window_head(~Z,r,j,window)
    case 1n++k 0n:
      +next = blocks_start(1n+w,1n+b)
      %A.add_succ(k,j) : Z(_)
      %Equal.sym(Nat,1n+j,next,aligned) : Z(Nat.add(k,_))
      walk(~Z,~w,~windows,k,w,next,1n+b,windows(1n+b),{==})
    case 1n++k 1n++r:
      (head,tail) = window
      %A.add_succ(k,j) : Z(_)
      walk(~Z,~w,~windows,k,r,1n+j,b,tail,
        Equal.trans(Nat,1n+Nat.add(r,1n+j),1n+(1n+Nat.add(r,j)),blocks_start(1n+w,1n+b),
          Equal.cong(Nat,Nat,v => 1n+v,Nat.add(r,1n+j),1n+Nat.add(r,j),A.add_succ(r,j)),aligned))

def AllBlocksZero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +width: Nat, +ctx: D, +x: G.State) -> Type:
  @+b: Nat -> {observed(~D,~choose,~(c => y => 0n),blocks_start(width,b),width,ctx,x) == 0n : Nat}

def block_window(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +width: Nat, +b: Nat, +ctx: D, +x: G.State,
  zero: {observed(~D,~choose,~(c => y => 0n),blocks_start(width,b),width,ctx,x) == 0n : Nat}) ->
  S.ZeroWindow(~(i => Zero(~D,~choose,ctx,x,i)),width,blocks_start(width,b)):
  window_from_sum(~D,~choose,width,blocks_start(width,b),ctx,x,
    Equal.trans(Nat,weighted_losses(~D,~choose,width,blocks_start(width,b),ctx,x),
      observed(~D,~choose,~(c => y => 0n),blocks_start(width,b),width,ctx,x),0n,
      Equal.sym(Nat,observed(~D,~choose,~(c => y => 0n),blocks_start(width,b),width,ctx,x),
        weighted_losses(~D,~choose,width,blocks_start(width,b),ctx,x),bag_loss_coefficients(~D,~choose,width,b,ctx,x)),zero))

# Transport the window while the width is still symbolic. This keeps the
# checker from normalizing seven levels of game branching during conversion.
def windows_at_width(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~ctx: D, ~x: G.State, ~width: Nat,
  ~zeros: AllBlocksZero(~D,~choose,width,ctx,x),
  +b: Nat) -> S.ZeroWindow(~(i => Zero(~D,~choose,ctx,x,i)),width,blocks_start(width,b)):
  block_window(~D,~choose,width,b,ctx,x,zeros(b))

def piece_from_windows(~Z: Nat -> Data, ~w: Nat, ~windows: @+b: Nat -> S.ZeroWindow(~Z,1n+w,blocks_start(1n+w,b)),
  +i: Nat) -> Z(i):
  %A.add_zero(i) : Z(_)
  walk(~Z,~w,~windows,i,w,0n,0n,windows(0n),{==})

def piece_from_bags(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~ctx: D, ~x: G.State, ~w: Nat,
  ~zeros: AllBlocksZero(~D,~choose,1n+w,ctx,x), +i: Nat) -> Zero(~D,~choose,ctx,x,i):
  piece_from_windows(~(j => Zero(~D,~choose,ctx,x,j)),~w,
    ~(b => windows_at_width(~D,~choose,~ctx,~x,~(1n+w),~zeros,b)),i)

# Guarantees: zero first-loss counts in every bag certify the same policy on every finite legal input from the actual new game.
law bag_loss_zero_survives:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~ctx: D
  for ~width_minus_one: Nat
  for ~zeros: AllBlocksZero(~D,~choose,1n+width_minus_one,ctx,G.init())
  for pieces: +List<G.Piece>
  {V.run(~D,~choose,ctx,pieces)(G.init()) == True{} : Bool}
def bag_loss_zero_survives(D,choose,ctx,width_minus_one,zeros,pieces):
  S.first_loss_zero_survives(~D,~choose,ctx,pieces,G.init(),i => piece_from_bags(~D,~choose,~ctx,~G.init(),~width_minus_one,~zeros,i))

def block_from_pieces(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~ctx: D, ~x: G.State,
  ~zero: S.AllCountsZero(~D,~choose,ctx,x), +width: Nat, +b: Nat) ->
  {observed(~D,~choose,~(c => y => 0n),blocks_start(width,b),width,ctx,x) == 0n : Nat}:
  Equal.trans(Nat,observed(~D,~choose,~(c => y => 0n),blocks_start(width,b),width,ctx,x),
    weighted_losses(~D,~choose,width,blocks_start(width,b),ctx,x),0n,
    bag_loss_coefficients(~D,~choose,width,b,ctx,x),sum_from_zeros(~D,~choose,~ctx,~x,~zero,width,blocks_start(width,b)))

# Guarantees: any policy that survives every finite legal input from the new game has zero first-loss count in every bag.
law bag_loss_survival_zero:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~ctx: D
  for ~safe: S.AllPrefixesSafe(~D,~choose,ctx,G.init())
  for +width: Nat
  for +b: Nat
  {observed(~D,~choose,~(c => y => 0n),blocks_start(width,b),width,ctx,G.init()) == 0n : Nat}
def bag_loss_survival_zero(D,choose,ctx,safe,width,b):
  block_from_pieces(~D,~choose,~ctx,~G.init(),~(i => S.first_loss_survival_zero(~D,~choose,~ctx,~G.init(),~safe,i)),width,b)

# The initial mask is 127. Later fresh boundaries save zero until the next draw.
# Guarantees: both fresh-mask representations produce the identical visible turn on any board and piece.
law bag_loss_fresh_draw:
  for +board: G.Board
  for +piece: G.Piece
  {G.draw(G.State{board,0},piece) == G.draw(G.State{board,127},piece) : Maybe<&2,G.Turn>}
def bag_loss_fresh_draw(board,piece):
  {==}

def BlockZero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, width: Nat, ctx: D, b: Nat) -> Data:
  {observed(~D,~choose,~(c => y => 0n),blocks_start(width,b),width,ctx,G.init()) == 0n : Nat}

# Guarantees: a proved recurrence on bag losses and its initial zero window suffice for new-game prefix safety. For seven turns use width_minus_one = 6.
law bag_loss_finite_certificate:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~ctx: D
  for ~width_minus_one: Nat
  for ~order_minus_one: Nat
  for ~extend: @+b: Nat -> S.ZeroWindow(~(i => BlockZero(~D,~choose,1n+width_minus_one,ctx,i)),1n+order_minus_one,b) ->
    BlockZero(~D,~choose,1n+width_minus_one,ctx,Nat.add(1n+order_minus_one,b))
  for +initial: S.ZeroWindow(~(i => BlockZero(~D,~choose,1n+width_minus_one,ctx,i)),1n+order_minus_one,0n)
  for pieces: +List<G.Piece>
  {V.run(~D,~choose,ctx,pieces)(G.init()) == True{} : Bool}
def bag_loss_finite_certificate(D,choose,ctx,width_minus_one,order_minus_one,extend,initial,pieces):
  bag_loss_zero_survives(~D,~choose,~ctx,~width_minus_one,
    ~(b => S.first_loss_recurrence_zero(~(i => BlockZero(~D,~choose,1n+width_minus_one,ctx,i)),~order_minus_one,~extend,initial,b)),pieces)

# A boundary solver can fold whole bags recursively and cache the exact
# endpoint states. Earlier bags pass only live endpoints to the next bag.
# The requested bag is the first one in which a failure contributes weight.
def boundary_loss(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +width: Nat, prior_bags: Nat, +ctx: D, x: G.State) -> Nat:
  match prior_bags:
    case 0n: S.bag_order_sum(~D,~choose,~(c => y => 0n),width,1n,ctx,x)
    case 1n++b:
      S.bag_order_sum(~D,~choose,~(c => y => boundary_loss(~D,~choose,width,b,c,y)),width,0n,ctx,x)

def same_sum(~f: G.Piece -> Nat, ~g: G.Piece -> Nat, ~each: @+p: G.Piece -> {f(p) == g(p) : Nat},
  pieces: +List<G.Piece>) -> {S.sum_terms(~f,pieces) == S.sum_terms(~g,pieces) : Nat}:
  match pieces:
    case Nil{}: {==}
    case Con{+p,+rest}:
      add_equal(f(p),g(p),S.sum_terms(~f,rest),S.sum_terms(~g,rest),each(p),same_sum(~f,~g,~each,rest))

def same_branch(~f: G.State -> Nat, ~g: G.State -> Nat, ~each: @+y: G.State -> {f(y) == g(y) : Nat},
  step: Maybe<&2,G.Outcome>) -> {S.loss_branch(0n,f,step) == S.loss_branch(0n,g,step) : Nat}:
  match step:
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}
    case Some{G.Played{y,lines}}: each(y)

def prepend_live(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~f: D -> G.State -> Nat, ~g: D -> G.State -> Nat,
  ~delay: Nat, ~agree: @+c: D -> @+y: G.State -> {f(c,y) == live_after(~D,~choose,~g,delay,c,y) : Nat},
  +remaining: Nat, +ctx: D, +x: G.State) ->
  {S.bag_order_sum(~D,~choose,~f,remaining,0n,ctx,x) == live_after(~D,~choose,~g,Nat.add(remaining,delay),ctx,x) : Nat}:
  match remaining:
    case 0n: agree(ctx,x)
    case 1n++n:
      same_sum(~(p => S.loss_branch(0n,y => S.bag_order_sum(~D,~choose,~f,n,0n,ctx,y),V.step(~D,~choose,ctx,G.draw(x,p)))),
        ~(p => S.loss_branch(0n,y => live_after(~D,~choose,~g,Nat.add(n,delay),ctx,y),V.step(~D,~choose,ctx,G.draw(x,p)))),
        ~(p => same_branch(~(y => S.bag_order_sum(~D,~choose,~f,n,0n,ctx,y)),~(y => live_after(~D,~choose,~g,Nat.add(n,delay),ctx,y)),
          ~(y => prepend_live(~D,~choose,~f,~g,~delay,~agree,n,ctx,y)),V.step(~D,~choose,ctx,G.draw(x,p)))),G.pieces())

# Guarantees: iterating the live whole-bag operator b times then counting first losses equals counting directly at offset width*b.
law bag_loss_boundary_exact:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +width: Nat
  for +b: Nat
  for +ctx: D
  for +x: G.State
  {boundary_loss(~D,~choose,width,b,ctx,x) == observed(~D,~choose,~(c => y => 0n),blocks_start(width,b),width,ctx,x) : Nat}
def bag_loss_boundary_exact(D,choose,width,b,ctx,x):
  match b:
    case 0n: {==}
    case 1n++k:
      prepend_live(~D,~choose,~(c => y => boundary_loss(~D,~choose,width,k,c,y)),
        ~(c => y => S.bag_order_sum(~D,~choose,~(ct => z => 0n),width,1n,c,y)),
        ~blocks_start(width,k),~(c => y => bag_loss_boundary_exact(~D,~choose,width,k,c,y)),width,ctx,x)

def BoundaryZero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, width: Nat, ctx: D, b: Nat) -> Data:
  {boundary_loss(~D,~choose,width,b,ctx,G.init()) == 0n : Nat}

# Guarantees: a zero-window recurrence on the recursively evaluated boundary operator certifies all finite legal prefixes from the new game.
law bag_loss_boundary_certificate:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~ctx: D
  for ~width_minus_one: Nat
  for ~order_minus_one: Nat
  for ~extend: @+b: Nat -> S.ZeroWindow(~(i => BoundaryZero(~D,~choose,1n+width_minus_one,ctx,i)),1n+order_minus_one,b) ->
    BoundaryZero(~D,~choose,1n+width_minus_one,ctx,Nat.add(1n+order_minus_one,b))
  for +initial: S.ZeroWindow(~(i => BoundaryZero(~D,~choose,1n+width_minus_one,ctx,i)),1n+order_minus_one,0n)
  for pieces: +List<G.Piece>
  {V.run(~D,~choose,ctx,pieces)(G.init()) == True{} : Bool}
def bag_loss_boundary_certificate(D,choose,ctx,width_minus_one,order_minus_one,extend,initial,pieces):
  bag_loss_zero_survives(~D,~choose,~ctx,~width_minus_one,
    ~(b => Equal.trans(Nat,observed(~D,~choose,~(c => y => 0n),blocks_start(1n+width_minus_one,b),1n+width_minus_one,ctx,G.init()),
      boundary_loss(~D,~choose,1n+width_minus_one,b,ctx,G.init()),0n,
      Equal.sym(Nat,boundary_loss(~D,~choose,1n+width_minus_one,b,ctx,G.init()),
        observed(~D,~choose,~(c => y => 0n),blocks_start(1n+width_minus_one,b),1n+width_minus_one,ctx,G.init()),
        bag_loss_boundary_exact(~D,~choose,1n+width_minus_one,b,ctx,G.init())),
      S.first_loss_recurrence_zero(~(i => BoundaryZero(~D,~choose,1n+width_minus_one,ctx,i)),~order_minus_one,~extend,initial,b))),pieces)
