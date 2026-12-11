# 18. First-loss coefficients across a checkpoint
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ../Tetris/Equality.bend as E
import ./FirstLossWords.bend as W
import ./Arithmetic.bend as A
import ./Equality.bend as Eq
import ./Policy.bend as Logic

# A population counts live draw prefixes ending at each exact board and bag.
type Group is Data:
  Group{state: G.State, ways: Nat}

# Most groups at a given depth have different remaining bags. Test that
# field first so these comparisons skip the ten columns.
def same(+x: G.State, +y: G.State) -> Bool:
  G.State{board,+mask} = x
  G.State{other,+remaining} = y
  Bool.and(E.column_same(mask,remaining),E.board_same(board,other))

def same_sound(+x: G.State,+y: G.State, +yes: {same(x,y) == True{} : Bool}) -> {x == y : G.State}:
  G.State{+board,+mask} = x
  G.State{+other,+remaining} = y
  +a = E.column_same(mask,remaining)
  +b = E.board_same(board,other)
  Eq.state_sound(G.State{board,mask},G.State{other,remaining},Logic.and_intro(b,a,Eq.and_right(a,b,yes),Eq.and_left(a,b,yes)))

def insert(+x: G.State, +ways: Nat, groups: +List<Group>) -> +List<Group>:
  match groups:
    case Nil{}: [Group{x,ways}]
    case Con{Group{+y,+n},+rest}:
      Bool.pick(+List<Group>,same(x,y),Con{Group{y,Nat.add(ways,n)},rest},
        Con{Group{y,n},insert(x,ways,rest)})

def add_step(ways: Nat, out: Maybe<&2,G.Outcome>, groups: +List<Group>) -> +List<Group>:
  match out:
    case Some{G.Played{y,lines}}: insert(y,ways,groups)
    case _: groups

def draws(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +ways: Nat,
  pieces: +List<G.Piece>, groups: +List<Group>) -> +List<Group>:
  match pieces:
    case Nil{}: groups
    case Con{p,rest}:
      add_step(ways,V.step(~D,~choose,ctx,G.draw(x,p)),draws(~D,~choose,ctx,x,ways,rest,groups))

def advance(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, groups: +List<Group>) -> +List<Group>:
  match groups:
    case Nil{}: []
    case Con{Group{x,n},rest}: draws(~D,~choose,ctx,x,n,G.pieces(),advance(~D,~choose,ctx,rest))

def after(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, d: Nat, groups: +List<Group>) -> +List<Group>:
  match d:
    case 0n: groups
    case 1n+n: after(~D,~choose,ctx,n,advance(~D,~choose,ctx,groups))

def observe(~D: Data, ~value: D -> G.State -> Nat, +ctx: D, groups: +List<Group>) -> Nat:
  match groups:
    case Nil{}: 0n
    case Con{Group{x,n},rest}: Nat.add(Nat.mul(n,value(ctx,x)),observe(~D,~value,ctx,rest))

# Observation is additive even when insert merges a prefix into an earlier one.
def insert_observe_at(~D: Data, ~v: D -> G.State -> Nat, +ctx: D, +x: G.State, +w: Nat,
  +y: G.State, +n: Nat, +rest: +List<Group>, +equal: Bool, tested: {same(x,y) == equal : Bool},
  tail: {observe(~D,~v,ctx,insert(x,w,rest)) == Nat.add(Nat.mul(w,v(ctx,x)),observe(~D,~v,ctx,rest)) : Nat}) ->
  {observe(~D,~v,ctx,Bool.pick(+List<Group>,equal,Con{Group{y,Nat.add(w,n)},rest},Con{Group{y,n},insert(x,w,rest)})) ==
    Nat.add(Nat.mul(w,v(ctx,x)),observe(~D,~v,ctx,Con{Group{y,n},rest})) : Nat}:
  match equal:
    case True{}:
      %Equal.sym(G.State,x,y,same_sound(x,y,tested)) :
        {Nat.add(Nat.mul(Nat.add(w,n),v(ctx,y)),observe(~D,~v,ctx,rest)) ==
         Nat.add(Nat.mul(w,v(ctx,_)),observe(~D,~v,ctx,Con{Group{y,n},rest})) : Nat}
      +a = v(ctx,y)
      +end = observe(~D,~v,ctx,rest)
      %Equal.sym(Nat,Nat.mul(Nat.add(w,n),a),Nat.add(Nat.mul(w,a),Nat.mul(n,a)),A.mul_sum(w,n,a)) :
        {Nat.add(_,end) == Nat.add(Nat.mul(w,a),Nat.add(Nat.mul(n,a),end)) : Nat}
      A.add_assoc(Nat.mul(w,a),Nat.mul(n,a),end)
    case False{}:
      +a = Nat.mul(w,v(ctx,x))
      +b = Nat.mul(n,v(ctx,y))
      +end = observe(~D,~v,ctx,rest)
      %Equal.sym(Nat,observe(~D,~v,ctx,insert(x,w,rest)),Nat.add(a,end),tail) :
        {Nat.add(b,_) == Nat.add(a,Nat.add(b,end)) : Nat}
      A.add_swap(b,a,end)

def insert_observe(~D: Data, ~v: D -> G.State -> Nat, +ctx: D, +x: G.State, +w: Nat, +groups: +List<Group>) ->
  {observe(~D,~v,ctx,insert(x,w,groups)) == Nat.add(Nat.mul(w,v(ctx,x)),observe(~D,~v,ctx,groups)) : Nat}:
  match groups:
    case Nil{}: {==}
    case Con{Group{+y,+n},+rest}:
      insert_observe_at(~D,~v,ctx,x,w,y,n,rest,same(x,y),{==},insert_observe(~D,~v,ctx,x,w,rest))

# The observable may use its own context, including a different policy's
# parameters and horizon. No future piece is supplied to the opening policy.
type Checkpoint<D: Data,C: Data> is Data:
  Checkpoint{opening: D, observation: C, depth: Nat}

def paths(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~C: Data, ~v: C -> G.State -> Nat,
  +ctx: D, +c: C, +depth: Nat, pieces: +List<G.Piece>, +x: G.State) -> Nat:
  match depth pieces:
    case 0n _: v(c,x)
    case 1n+n Nil{}: 0n
    case 1n++n Con{p,rest}:
      Nat.add(W.branch(0n,y => paths(~D,~choose,~C,~v,ctx,c,n,G.pieces(),y),V.step(~D,~choose,ctx,G.draw(x,p))),
        paths(~D,~choose,~C,~v,ctx,c,1n+n,rest,x))

def continuation(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~C: Data, ~v: C -> G.State -> Nat,
  cut: Checkpoint<D,C>, x: G.State) -> Nat:
  Checkpoint{ctx,c,d} = cut
  paths(~D,~choose,~C,~v,ctx,c,d,G.pieces(),x)

def total(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~C: Data, ~v: C -> G.State -> Nat,
  +ctx: D, +c: C, +d: Nat, groups: +List<Group>) -> Nat:
  observe(~Checkpoint<D,C>,~(cut => y => continuation(~D,~choose,~C,~v,cut,y)),Checkpoint{ctx,c,d},groups)

def scale_zero(w: Nat) -> {Nat.mul(w,0n) == 0n : Nat}:
  match w:
    case 0n: {==}
    case 1n+k: scale_zero(k)

def add_step_observe(~C: Data, ~v: C -> G.State -> Nat, +c: C, +w: Nat, +out: Maybe<&2,G.Outcome>, +groups: +List<Group>) ->
  {observe(~C,~v,c,add_step(w,out,groups)) == Nat.add(Nat.mul(w,W.branch(0n,y => v(c,y),out)),observe(~C,~v,c,groups)) : Nat}:
  match out:
    case Some{G.Played{+y,lines}}: insert_observe(~C,~v,c,y,w,groups)
    case None{}: Equal.cong(Nat,Nat,k => Nat.add(k,observe(~C,~v,c,groups)),0n,Nat.mul(w,0n),Equal.sym(Nat,Nat.mul(w,0n),0n,scale_zero(w)))
    case Some{G.Invalid{}}: Equal.cong(Nat,Nat,k => Nat.add(k,observe(~C,~v,c,groups)),0n,Nat.mul(w,0n),Equal.sym(Nat,Nat.mul(w,0n),0n,scale_zero(w)))
    case Some{G.TopOut{}}: Equal.cong(Nat,Nat,k => Nat.add(k,observe(~C,~v,c,groups)),0n,Nat.mul(w,0n),Equal.sym(Nat,Nat.mul(w,0n),0n,scale_zero(w)))

def scale_sum(+w: Nat,+a: Nat,+b: Nat) -> {Nat.mul(w,Nat.add(a,b)) == Nat.add(Nat.mul(w,a),Nat.mul(w,b)) : Nat}:
  match w:
    case 0n: {==}
    case 1n++k:
      +left = Nat.mul(k,a)
      +right = Nat.mul(k,b)
      %Equal.sym(Nat,Nat.add(Nat.add(a,left),Nat.add(b,right)),Nat.add(Nat.add(a,b),Nat.add(left,right)),A.regroup(a,left,b,right)) :
        {Nat.add(Nat.add(a,b),Nat.mul(k,Nat.add(a,b))) == _ : Nat}
      Equal.cong(Nat,Nat,t => Nat.add(Nat.add(a,b),t),Nat.mul(k,Nat.add(a,b)),Nat.add(left,right),scale_sum(k,a,b))

def draws_total(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~C: Data, ~v: C -> G.State -> Nat,
  +ctx: D, +c: C, +d: Nat, +x: G.State, +w: Nat, +ps: +List<G.Piece>, +gs: +List<Group>) ->
  {total(~D,~choose,~C,~v,ctx,c,d,draws(~D,~choose,ctx,x,w,ps,gs)) ==
    Nat.add(Nat.mul(w,paths(~D,~choose,~C,~v,ctx,c,1n+d,ps,x)),total(~D,~choose,~C,~v,ctx,c,d,gs)) : Nat}:
  match ps:
    case Nil{}:
      +end = total(~D,~choose,~C,~v,ctx,c,d,gs)
      Equal.cong(Nat,Nat,k => Nat.add(k,end),0n,Nat.mul(w,0n),Equal.sym(Nat,Nat.mul(w,0n),0n,scale_zero(w)))
    case Con{+p,+rest}:
      +out = V.step(~D,~choose,ctx,G.draw(x,p))
      +base = draws(~D,~choose,ctx,x,w,rest,gs)
      +a = W.branch(0n,y => paths(~D,~choose,~C,~v,ctx,c,d,G.pieces(),y),out)
      +b = paths(~D,~choose,~C,~v,ctx,c,1n+d,rest,x)
      +end = total(~D,~choose,~C,~v,ctx,c,d,gs)
      %Equal.sym(Nat,total(~D,~choose,~C,~v,ctx,c,d,add_step(w,out,base)),Nat.add(Nat.mul(w,a),total(~D,~choose,~C,~v,ctx,c,d,base)),
        add_step_observe(~Checkpoint<D,C>,~(cut => y => continuation(~D,~choose,~C,~v,cut,y)),Checkpoint{ctx,c,d},w,out,base)) :
        {_ == Nat.add(Nat.mul(w,Nat.add(a,b)),end) : Nat}
      %Equal.sym(Nat,total(~D,~choose,~C,~v,ctx,c,d,base),Nat.add(Nat.mul(w,b),end),draws_total(~D,~choose,~C,~v,ctx,c,d,x,w,rest,gs)) :
        {Nat.add(Nat.mul(w,a),_) == Nat.add(Nat.mul(w,Nat.add(a,b)),end) : Nat}
      %Equal.sym(Nat,Nat.mul(w,Nat.add(a,b)),Nat.add(Nat.mul(w,a),Nat.mul(w,b)),scale_sum(w,a,b)) :
        {Nat.add(Nat.mul(w,a),Nat.add(Nat.mul(w,b),end)) == Nat.add(_,end) : Nat}
      Equal.sym(Nat,Nat.add(Nat.add(Nat.mul(w,a),Nat.mul(w,b)),end),Nat.add(Nat.mul(w,a),Nat.add(Nat.mul(w,b),end)),
        A.add_assoc(Nat.mul(w,a),Nat.mul(w,b),end))

def advance_total(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~C: Data, ~v: C -> G.State -> Nat,
  +ctx: D, +c: C, +d: Nat, +gs: +List<Group>) ->
  {total(~D,~choose,~C,~v,ctx,c,d,advance(~D,~choose,ctx,gs)) == total(~D,~choose,~C,~v,ctx,c,1n+d,gs) : Nat}:
  match gs:
    case Nil{}: {==}
    case Con{Group{+x,+w},+rest}:
      +base = advance(~D,~choose,ctx,rest)
      +a = Nat.mul(w,paths(~D,~choose,~C,~v,ctx,c,1n+d,G.pieces(),x))
      Equal.trans(Nat,total(~D,~choose,~C,~v,ctx,c,d,draws(~D,~choose,ctx,x,w,G.pieces(),base)),
        Nat.add(a,total(~D,~choose,~C,~v,ctx,c,d,base)),Nat.add(a,total(~D,~choose,~C,~v,ctx,c,1n+d,rest)),
        draws_total(~D,~choose,~C,~v,ctx,c,d,x,w,G.pieces(),base),
        Equal.cong(Nat,Nat,k => Nat.add(a,k),total(~D,~choose,~C,~v,ctx,c,d,base),total(~D,~choose,~C,~v,ctx,c,1n+d,rest),
          advance_total(~D,~choose,~C,~v,ctx,c,d,rest)))

def base_total(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~C: Data, ~v: C -> G.State -> Nat,
  +ctx: D, +c: C, +gs: +List<Group>) ->
  {observe(~C,~v,c,gs) == total(~D,~choose,~C,~v,ctx,c,0n,gs) : Nat}:
  match gs:
    case Nil{}: {==}
    case Con{Group{+x,+w},+rest}:
      Equal.cong(Nat,Nat,k => Nat.add(Nat.mul(w,v(c,x)),k),observe(~C,~v,c,rest),total(~D,~choose,~C,~v,ctx,c,0n,rest),
        base_total(~D,~choose,~C,~v,ctx,c,rest))

# Guarantees: every exact-state population reached after d placements has the same weighted observation as summing the continuation over every surviving draw prefix.
law first_loss_population_transfer:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~C: Data
  for ~v: C -> G.State -> Nat
  for +ctx: D
  for +c: C
  for +d: Nat
  for +gs: +List<Group>
  {observe(~C,~v,c,after(~D,~choose,ctx,d,gs)) == total(~D,~choose,~C,~v,ctx,c,d,gs) : Nat}
def first_loss_population_transfer(D,choose,C,v,ctx,c,d,gs):
  match d:
    case 0n: base_total(~D,~choose,~C,~v,ctx,c,gs)
    case 1n++n:
      +next = advance(~D,~choose,ctx,gs)
      Equal.trans(Nat,observe(~C,~v,c,after(~D,~choose,ctx,n,next)),total(~D,~choose,~C,~v,ctx,c,n,next),
        total(~D,~choose,~C,~v,ctx,c,1n+n,gs),first_loss_population_transfer(~D,~choose,~C,~v,ctx,c,n,next),
        advance_total(~D,~choose,~C,~v,ctx,c,n,gs))

def unit_weight(+v: Nat) -> {Nat.add(Nat.mul(1n,v),0n) == v : Nat}:
  Equal.trans(Nat,Nat.add(Nat.add(v,0n),0n),Nat.add(v,0n),v,A.add_zero(Nat.add(v,0n)),A.add_zero(v))

# For a new game every surviving input prefix initially has weight one.
def from_one(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~C: Data, ~v: C -> G.State -> Nat,
  +ctx: D, +c: C, +d: Nat, +x: G.State) ->
  {paths(~D,~choose,~C,~v,ctx,c,d,G.pieces(),x) == observe(~C,~v,c,after(~D,~choose,ctx,d,[Group{x,1n}])) : Nat}:
  +lhs = paths(~D,~choose,~C,~v,ctx,c,d,G.pieces(),x)
  +gs = {[Group{x,1n}] : +List<Group>}
  +out = observe(~C,~v,c,after(~D,~choose,ctx,d,gs))
  Equal.trans(Nat,lhs,Nat.add(Nat.mul(1n,lhs),0n),out,
    Equal.sym(Nat,Nat.add(Nat.mul(1n,lhs),0n),lhs,unit_weight(lhs)),
    Equal.sym(Nat,out,total(~D,~choose,~C,~v,ctx,c,d,gs),first_loss_population_transfer(~D,~choose,~C,~v,ctx,c,d,gs)))

# A concrete population can be substituted without unfolding the history
# sum. The observation and its parameters remain arbitrary.
def observe_after(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~C: Data, ~v: C -> G.State -> Nat,
  +ctx: D, +c: C, +d: Nat, +gs: +List<Group>, +end: +List<Group>,
  checked: {after(~D,~choose,ctx,d,gs) == end : +List<Group>}) ->
  {total(~D,~choose,~C,~v,ctx,c,d,gs) == observe(~C,~v,c,end) : Nat}:
  %checked : {total(~D,~choose,~C,~v,ctx,c,d,gs) == observe(~C,~v,c,_) : Nat}
  Equal.sym(Nat,observe(~C,~v,c,after(~D,~choose,ctx,d,gs)),total(~D,~choose,~C,~v,ctx,c,d,gs),
    first_loss_population_transfer(~D,~choose,~C,~v,ctx,c,d,gs))

# Folding a prefix of a population into a known accumulator lets large
# concrete equalities be verified in smaller conversions.
def push(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, prefix: +List<Group>, dest: +List<Group>) -> +List<Group>:
  match prefix:
    case Nil{}: dest
    case Con{Group{x,w},rest}: draws(~D,~choose,ctx,x,w,G.pieces(),push(~D,~choose,ctx,rest,dest))

def split_advance(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +prefix: +List<Group>, +tail: +List<Group>) ->
  {advance(~D,~choose,ctx,List.append(&2,Group,prefix,tail)) == push(~D,~choose,ctx,prefix,advance(~D,~choose,ctx,tail)) : +List<Group>}:
  match prefix:
    case Nil{}: {==}
    case Con{Group{+x,+w},+rest}:
      Equal.cong(+List<Group>,+List<Group>,gs => draws(~D,~choose,ctx,x,w,G.pieces(),gs),
        advance(~D,~choose,ctx,List.append(&2,Group,rest,tail)),push(~D,~choose,ctx,rest,advance(~D,~choose,ctx,tail)),
        split_advance(~D,~choose,ctx,rest,tail))

def join_advance(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +prefix: +List<Group>, +tail: +List<Group>,
  +mid: +List<Group>, +dest: +List<Group>, right: {advance(~D,~choose,ctx,tail) == mid : +List<Group>},
  left: {push(~D,~choose,ctx,prefix,mid) == dest : +List<Group>}) ->
  {advance(~D,~choose,ctx,List.append(&2,Group,prefix,tail)) == dest : +List<Group>}:
  %Equal.sym(+List<Group>,advance(~D,~choose,ctx,List.append(&2,Group,prefix,tail)),push(~D,~choose,ctx,prefix,advance(~D,~choose,ctx,tail)),
    split_advance(~D,~choose,ctx,prefix,tail)) : {_ == dest : +List<Group>}
  %Equal.sym(+List<Group>,advance(~D,~choose,ctx,tail),mid,right) : {push(~D,~choose,ctx,prefix,_) == dest : +List<Group>}
  left
