# 12. A finite quotient for piece-by-piece first loss
# Class numbers run from zero to width-1. Dot products count distinct draws
# into each class, including draws that reach the very same board.
import Base
import ./FirstLossSeries.bend as S
import ./Arithmetic.bend as A
import ./Cycles.bend as C
import ./Capacity.bend as Cap
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ../Tetris/State.bend as R
import ../Tetris/Cells.bend as Cells

def comm(+a: Nat,+b: Nat) -> {Nat.mul(a,b) == Nat.mul(b,a) : Nat}:
  match a:
    case 0n: Equal.sym(Nat,Nat.mul(b,0n),0n,S.times_zero(b))
    case 1n++k:
      %Equal.sym(Nat,Nat.mul(b,1n+k),Nat.add(b,Nat.mul(b,k)),Cap.mul_succ(b,k)) : {Nat.add(b,Nat.mul(k,b)) == _ : Nat}
      Equal.cong(Nat,Nat,j => Nat.add(b,j),Nat.mul(k,b),Nat.mul(b,k),comm(k,b))

def swap_tail(+a: Nat,+b: Nat,+c: Nat) ->
  {Nat.mul(Nat.mul(a,b),c) == Nat.mul(Nat.mul(a,c),b) : Nat}:
  %Equal.sym(Nat,Nat.mul(Nat.mul(a,c),b),Nat.mul(a,Nat.mul(c,b)),C.mul_assoc(a,c,b)) : {Nat.mul(Nat.mul(a,b),c) == _ : Nat}
  Equal.trans(Nat,Nat.mul(Nat.mul(a,b),c),Nat.mul(a,Nat.mul(b,c)),Nat.mul(a,Nat.mul(c,b)),C.mul_assoc(a,b,c),
    Equal.cong(Nat,Nat,t => Nat.mul(a,t),Nat.mul(b,c),Nat.mul(c,b),comm(b,c)))

def dot(~row: Nat -> Nat, ~values: Nat -> Nat, n: Nat) -> Nat:
  match n:
    case 0n: 0n
    case 1n++k: Nat.add(Nat.mul(row(k),values(k)),dot(~row,~values,k))

# This row is a unit vector at the classified board.
def unit(i: Nat,j: Nat) -> Nat:
  Cells.weight(Nat.is_eq(i,j))

def no_index(+i: Nat, lt: {Nat.is_lt(i,0n) == True{} : Bool}) -> Empty:
  match i:
    case 0n: A.false_true(lt)
    case 1n+k: A.false_true(lt)

def strict_of_succ_le(+a: Nat,+b: Nat, le: {Nat.is_le(1n+a,b) == True{} : Bool}) -> {Nat.is_lt(a,b) == True{} : Bool}:
  match a b:
    case 0n 0n: le
    case 0n 1n+k: {==}
    case 1n+k 0n: le
    case 1n+k 1n+m: strict_of_succ_le(k,m,le)

def lift_index(+i: Nat,+k: Nat, which: Either<&2,&2,{i == k : Nat},{Nat.is_lt(i,k) == True{} : Bool}>) ->
  Either<&2,&2,{1n+i == 1n+k : Nat},{Nat.is_lt(1n+i,1n+k) == True{} : Bool}>:
  match which:
    case Inl{same}: Inl{Equal.cong(Nat,Nat,t => 1n+t,i,k,same)}
    case Inr{lt}: Inr{lt}

def split_index(+i: Nat,+k: Nat, bound: {Nat.is_lt(i,1n+k) == True{} : Bool}) ->
  Either<&2,&2,{i == k : Nat},{Nat.is_lt(i,k) == True{} : Bool}>:
  match i k:
    case 0n 0n: Inl{{==}}
    case 0n 1n+j: Inr{{==}}
    case 1n++j 0n: Empty.absurd(Either<&2,&2,{1n+j == 0n : Nat},{Nat.is_lt(1n+j,0n) == True{} : Bool}>,no_index(j,bound))
    case 1n++j 1n++m:
      lift_index(j,m,split_index(j,m,bound))

def eq_self(+i: Nat) -> {unit(i,i) == 1n : Nat}:
  match i:
    case 0n: {==}
    case 1n+k: eq_self(k)

def miss(+i: Nat,+k: Nat, less: {Nat.is_lt(i,k) == True{} : Bool}) ->
  {unit(i,k) == 0n : Nat} & {unit(k,i) == 0n : Nat}:
  match i k:
    case 0n 0n: Empty.absurd({1n == 0n : Nat} & {1n == 0n : Nat},A.false_true(less))
    case 0n 1n+j: ({==},{==})
    case 1n+j 0n: ({==},{==})
    case 1n+j 1n+k: miss(j,k,less)

def forward(+i: Nat,+k: Nat, pair: {unit(i,k) == 0n : Nat} & {unit(k,i) == 0n : Nat}) -> {unit(i,k) == 0n : Nat}:
  (first,second) = pair
  first

def backward(+i: Nat,+k: Nat, pair: {unit(i,k) == 0n : Nat} & {unit(k,i) == 0n : Nat}) -> {unit(k,i) == 0n : Nat}:
  (first,second) = pair
  second

def past_end(~values: Nat -> Nat, +n: Nat, +i: Nat, +bound: {Nat.is_le(n,i) == True{} : Bool}) ->
  {dot(~(j => unit(i,j)),~values,n) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n++k:
      zero = backward(k,i,miss(k,i,strict_of_succ_le(k,i,bound)))
      %Equal.sym(Nat,unit(i,k),0n,zero) : {Nat.add(Nat.mul(_,values(k)),dot(~(j => unit(i,j)),~values,k)) == 0n : Nat}
      past_end(~values,k,i,A.le_trans(k,1n+k,i,A.le_step(k,k,A.le_refl(k)),bound))

def read_last(~values: Nat -> Nat, +k: Nat) ->
  {dot(~(j => unit(k,j)),~values,1n+k) == values(k) : Nat}:
  %Equal.sym(Nat,unit(k,k),1n,eq_self(k)) : {Nat.add(Nat.mul(_,values(k)),dot(~(j => unit(k,j)),~values,k)) == values(k) : Nat}
  %Equal.sym(Nat,dot(~(j => unit(k,j)),~values,k),0n,past_end(~values,k,k,A.le_refl(k))) :
    {Nat.add(Nat.mul(1n,values(k)),_) == values(k) : Nat}
  Equal.trans(Nat,Nat.add(Nat.add(values(k),0n),0n),Nat.add(values(k),0n),values(k),A.add_zero(Nat.add(values(k),0n)),A.add_zero(values(k)))

def read_step(~values: Nat -> Nat,+k: Nat,+i: Nat, which: Either<&2,&2,{i == k : Nat},{Nat.is_lt(i,k) == True{} : Bool}>,
  prior: {Nat.is_lt(i,k) == True{} : Bool} -> {dot(~(j => unit(i,j)),~values,k) == values(i) : Nat}) ->
  {dot(~(j => unit(i,j)),~values,1n+k) == values(i) : Nat}:
  match which:
    case Inl{+eq}:
      %Equal.sym(Nat,i,k,eq) : {dot(~(j => unit(_,j)),~values,1n+k) == values(i) : Nat}
      %Equal.sym(Nat,i,k,eq) : {dot(~(j => unit(k,j)),~values,1n+k) == values(_) : Nat}
      read_last(~values,k)
    case Inr{+lt}:
      zero = forward(i,k,miss(i,k,lt))
      %Equal.sym(Nat,unit(i,k),0n,zero) : {Nat.add(Nat.mul(_,values(k)),dot(~(j => unit(i,j)),~values,k)) == values(i) : Nat}
      prior(lt)

def read_unit(~values: Nat -> Nat,+n: Nat,+i: Nat, bound: {Nat.is_lt(i,n) == True{} : Bool}) ->
  {dot(~(j => unit(i,j)),~values,n) == values(i) : Nat}:
  match n:
    case 0n: Empty.absurd({0n == values(i) : Nat},no_index(i,bound))
    case 1n++k: read_step(~values,k,i,split_index(i,k,bound),lt => read_unit(~values,k,i,lt))

def hits(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~label: G.State -> Nat,+ctx: D,+x: G.State,+j: Nat) -> Nat:
  S.turn(~D,~choose,~(y => unit(label(y),j)),ctx,0n,x)

def group_draws(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~label: G.State -> Nat,~values: Nat -> Nat,
  +n: Nat,+ctx: D,+x: G.State) ->
  {S.turn(~D,~choose,~(y => dot(~(j => unit(label(y),j)),~values,n)),ctx,0n,x) ==
   dot(~(j => hits(~D,~choose,~label,ctx,x,j)),~values,n) : Nat}:
  match n:
    case 0n: S.turn_empty(~D,~choose,ctx,x)
    case 1n++k:
      %group_draws(~D,~choose,~label,~values,k,ctx,x) :
        {S.turn(~D,~choose,~(y => dot(~(j => unit(label(y),j)),~values,1n+k)),ctx,0n,x) ==
         Nat.add(Nat.mul(hits(~D,~choose,~label,ctx,x,k),values(k)),_) : Nat}
      S.turn_linear(~D,~choose,~(y => dot(~(j => unit(label(y),j)),~values,1n+k)),~(y => unit(label(y),k)),
        ~(y => dot(~(j => unit(label(y),j)),~values,k)),~values(k),~(y => {==}),ctx,0n,0n,0n,{==},x)

# Give all class probabilities one positive denominator L. A finite set of
# rational rows always permits this. L need not be the actual draw count.
# At depth n+1, at(c,n) below is the class numerator over L^(n+1).
def at(~loss: Nat -> Nat,~rows: Nat -> Nat -> Nat,~width: Nat,offset: Nat,+c: Nat) -> Nat:
  match offset:
    case 0n: loss(c)
    case 1n+n: dot(~(j => rows(c,j)),~(j => at(~loss,~rows,~width,n,j)),width)

def phase(x: G.State) -> Nat:
  Cells.column_count(R.state_bag(x))

def draws(k: Nat) -> Nat:
  match k:
    case 0n: 7n
    case 1n+i: 1n+i

def mass(+l: Nat,n: Nat) -> Nat:
  match n:
    case 0n: l
    case 1n+i: Nat.mul(mass(l,i),l)

def advance(+k: Nat,+n: Nat) ->
  {Nat.mul(S.prefix_count(n,S.next_phase(k)),draws(k)) == S.prefix_count(1n+n,k) : Nat}:
  match k:
    case 0n: comm(S.prefix_count(n,6n),7n)
    case 1n++h: comm(S.prefix_count(n,h),1n+h)

def scaled_term(+r: Nat,+s: Nat,+a: Nat,+b: Nat,+v: Nat,row: {Nat.mul(r,a) == Nat.mul(s,b) : Nat}) ->
  {Nat.mul(Nat.mul(r,v),a) == Nat.mul(Nat.mul(s,v),b) : Nat}:
  %Equal.sym(Nat,Nat.mul(Nat.mul(r,v),a),Nat.mul(Nat.mul(r,a),v),swap_tail(r,v,a)) : {_ == Nat.mul(Nat.mul(s,v),b) : Nat}
  %Equal.sym(Nat,Nat.mul(Nat.mul(s,v),b),Nat.mul(Nat.mul(s,b),v),swap_tail(s,v,b)) : {Nat.mul(Nat.mul(r,a),v) == _ : Nat}
  Equal.cong(Nat,Nat,t => Nat.mul(t,v),Nat.mul(r,a),Nat.mul(s,b),row)

def dot_scaled(~r: Nat -> Nat,~s: Nat -> Nat,~v: Nat -> Nat,~a: Nat,~b: Nat,
  ~row: @+j: Nat -> {Nat.mul(r(j),a) == Nat.mul(s(j),b) : Nat},n: Nat) ->
  {Nat.mul(dot(~r,~v,n),a) == Nat.mul(dot(~s,~v,n),b) : Nat}:
  match n:
    case 0n: {==}
    case 1n++k:
      %Equal.sym(Nat,Nat.mul(dot(~r,~v,1n+k),a),Nat.add(Nat.mul(Nat.mul(r(k),v(k)),a),Nat.mul(dot(~r,~v,k),a)),S.mul_sum(Nat.mul(r(k),v(k)),dot(~r,~v,k),a)) :
        {_ == Nat.mul(dot(~s,~v,1n+k),b) : Nat}
      %Equal.sym(Nat,Nat.mul(dot(~s,~v,1n+k),b),Nat.add(Nat.mul(Nat.mul(s(k),v(k)),b),Nat.mul(dot(~s,~v,k),b)),S.mul_sum(Nat.mul(s(k),v(k)),dot(~s,~v,k),b)) :
        {Nat.add(Nat.mul(Nat.mul(r(k),v(k)),a),Nat.mul(dot(~r,~v,k),a)) == _ : Nat}
      S.add_equal(Nat.mul(Nat.mul(r(k),v(k)),a),Nat.mul(Nat.mul(s(k),v(k)),b),Nat.mul(dot(~r,~v,k),a),Nat.mul(dot(~s,~v,k),b),
        scaled_term(r(k),s(k),a,b,v(k),row(k)),dot_scaled(~r,~s,~v,~a,~b,~row,k))

def Live(~inside: G.State -> Data,~k: Nat,y: G.State) -> Data:
  Sigma<&2,&2,inside(y),_ => {phase(y) == k : Nat}>

def both_live(~inside: G.State -> Data,~k: Nat,+step: Maybe<&2,G.Outcome>,inside_y: S.LiveIn(~inside,step),
  phase_y: S.LiveIn(~(y => {phase(y) == k : Nat}),step)) -> S.LiveIn(~(y => Live(~inside,~k,y)),step):
  match step:
    case None{}: Unit{}
    case Some{G.Invalid{}}: Unit{}
    case Some{G.TopOut{}}: Unit{}
    case Some{G.Played{y,lines}}: (inside_y,phase_y)

def branch_balance(~f: G.State -> Nat,~g: G.State -> Nat,~a: Nat,~b: Nat,~inside: G.State -> Data,
  ~each: @+y: G.State -> inside(y) -> {Nat.mul(f(y),a) == Nat.mul(g(y),b) : Nat},+step: Maybe<&2,G.Outcome>,m: S.LiveIn(~inside,step)) ->
  {Nat.mul(S.loss_branch(0n,f,step),a) == Nat.mul(S.loss_branch(0n,g,step),b) : Nat}:
  match step:
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}
    case Some{G.Played{+y,lines}}: each(y,m)

def sum_balance(~f: G.Piece -> Nat,~g: G.Piece -> Nat,~a: Nat,~b: Nat,
  ~each: @+p: G.Piece -> {Nat.mul(f(p),a) == Nat.mul(g(p),b) : Nat},+pieces: +List<G.Piece>) ->
  {Nat.mul(S.sum_terms(~f,pieces),a) == Nat.mul(S.sum_terms(~g,pieces),b) : Nat}:
  %S.sum_scaled(~(p => Nat.mul(f(p),a)),~f,~a,~(p => {==}),pieces) :
    {_ == Nat.mul(S.sum_terms(~g,pieces),b) : Nat}
  %S.sum_scaled(~(p => Nat.mul(g(p),b)),~g,~b,~(p => {==}),pieces) :
    {S.sum_terms(~(p => Nat.mul(f(p),a)),pieces) == _ : Nat}
  S.same_sum(~(p => Nat.mul(f(p),a)),~(p => Nat.mul(g(p),b)),~each,pieces)

# Combine the induction equality f*a=g*b with the one-piece equality g*l=h*e.
# The suffix denominator b is the same at every legal live successor of x.
def extend_fraction(+f: Nat,+g: Nat,+h: Nat,+a: Nat,+b: Nat,+l: Nat,+e: Nat,
  prior: {Nat.mul(f,a) == Nat.mul(g,b) : Nat}, row: {Nat.mul(g,l) == Nat.mul(h,e) : Nat}) ->
  {Nat.mul(f,Nat.mul(a,l)) == Nat.mul(h,Nat.mul(b,e)) : Nat}:
  %C.mul_assoc(f,a,l) : {_ == Nat.mul(h,Nat.mul(b,e)) : Nat}
  %C.mul_assoc(h,b,e) : {Nat.mul(Nat.mul(f,a),l) == _ : Nat}
  Equal.trans(Nat,Nat.mul(Nat.mul(f,a),l),Nat.mul(Nat.mul(g,b),l),Nat.mul(Nat.mul(h,b),e),
    Equal.cong(Nat,Nat,t => Nat.mul(t,l),Nat.mul(f,a),Nat.mul(g,b),prior),
    Equal.trans(Nat,Nat.mul(Nat.mul(g,b),l),Nat.mul(Nat.mul(g,l),b),Nat.mul(Nat.mul(h,b),e),swap_tail(g,b,l),
      Equal.trans(Nat,Nat.mul(Nat.mul(g,l),b),Nat.mul(Nat.mul(h,e),b),Nat.mul(Nat.mul(h,b),e),
        Equal.cong(Nat,Nat,t => Nat.mul(t,b),Nat.mul(g,l),Nat.mul(h,e),row),swap_tail(h,e,b))))

def ClassCoefficient(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~label: G.State -> Nat,~loss: Nat -> Nat,~rows: Nat -> Nat -> Nat,
  ~width: Nat,~l: Nat,+i: Nat,+ctx: D,+x: G.State) -> Data:
  {Nat.mul(S.loss_count(~D,~choose,i,ctx,x),mass(l,i)) ==
   Nat.mul(at(~loss,~rows,~width,i,label(x)),S.prefix_count(1n+i,phase(x))) : Nat}

def align_successor(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~label: G.State -> Nat,~loss: Nat -> Nat,~rows: Nat -> Nat -> Nat,
  ~width: Nat,~l: Nat,~inside: G.State -> Data,~ctx: D,~k: Nat,~n: Nat,
  ~bounded: @+y: G.State -> inside(y) -> {Nat.is_lt(label(y),width) == True{} : Bool},
  ~prior: @+y: G.State -> inside(y) -> ClassCoefficient(~D,~choose,~label,~loss,~rows,~width,~l,n,ctx,y),
  +y: G.State,+m: Live(~inside,~k,y)) ->
  {Nat.mul(S.loss_count(~D,~choose,n,ctx,y),mass(l,n)) ==
   Nat.mul(dot(~(j => unit(label(y),j)),~(j => at(~loss,~rows,~width,n,j)),width),S.prefix_count(1n+n,k)) : Nat}:
  (+local,phase_y) = m
  %phase_y : {Nat.mul(S.loss_count(~D,~choose,n,ctx,y),mass(l,n)) ==
    Nat.mul(dot(~(j => unit(label(y),j)),~(j => at(~loss,~rows,~width,n,j)),width),S.prefix_count(1n+n,_)) : Nat}
  %Equal.sym(Nat,dot(~(j => unit(label(y),j)),~(j => at(~loss,~rows,~width,n,j)),width),at(~loss,~rows,~width,n,label(y)),
    read_unit(~(j => at(~loss,~rows,~width,n,j)),width,label(y),bounded(y,local))) :
    {Nat.mul(S.loss_count(~D,~choose,n,ctx,y),mass(l,n)) == Nat.mul(_,S.prefix_count(1n+n,phase(y))) : Nat}
  prior(y,local)

def step_sum(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~ctx: D,~inside: G.State -> Data,~closed: S.Closed(~D,~choose,~ctx,~inside),
  ~label: G.State -> Nat,~loss: Nat -> Nat,~rows: Nat -> Nat -> Nat,~width: Nat,~l: Nat,
  ~bounded: @+y: G.State -> inside(y) -> {Nat.is_lt(label(y),width) == True{} : Bool},~n: Nat,
  ~prior: @+y: G.State -> inside(y) -> ClassCoefficient(~D,~choose,~label,~loss,~rows,~width,~l,n,ctx,y),+x: G.State,+m: inside(x)) ->
  {Nat.mul(S.loss_count(~D,~choose,1n+n,ctx,x),mass(l,n)) ==
   Nat.mul(dot(~(j => hits(~D,~choose,~label,ctx,x,j)),~(j => at(~loss,~rows,~width,n,j)),width),S.prefix_count(1n+n,S.next_phase(phase(x)))) : Nat}:
  +k = S.next_phase(phase(x))
  %group_draws(~D,~choose,~label,~(j => at(~loss,~rows,~width,n,j)),width,ctx,x) :
    {Nat.mul(S.loss_count(~D,~choose,1n+n,ctx,x),mass(l,n)) == Nat.mul(_,S.prefix_count(1n+n,k)) : Nat}
  sum_balance(~(p => S.loss_branch(0n,y => S.loss_count(~D,~choose,n,ctx,y),V.step(~D,~choose,ctx,G.draw(x,p)))),
    ~(p => S.loss_branch(0n,y => dot(~(j => unit(label(y),j)),~(j => at(~loss,~rows,~width,n,j)),width),V.step(~D,~choose,ctx,G.draw(x,p)))),
    ~mass(l,n),~S.prefix_count(1n+n,k),
    ~(p => branch_balance(~(y => S.loss_count(~D,~choose,n,ctx,y)),~(y => dot(~(j => unit(label(y),j)),~(j => at(~loss,~rows,~width,n,j)),width)),
      ~mass(l,n),~S.prefix_count(1n+n,k),~(y => Live(~inside,~k,y)),~(y => h => align_successor(~D,~choose,~label,~loss,~rows,~width,~l,~inside,~ctx,~k,~n,~bounded,~prior,y,h)),
      V.step(~D,~choose,ctx,G.draw(x,p)),both_live(~inside,~k,V.step(~D,~choose,ctx,G.draw(x,p)),closed(x,m,p),
        S.step_phase(~D,~choose,ctx,k,G.draw(x,p),S.after_draw(x,p))))),G.pieces())

def denominator_step(+k: Nat) -> {S.prefix_count(1n,k) == draws(k) : Nat}:
  match k:
    case 0n: {==}
    case 1n++j: Equal.sym(Nat,1n+j,Nat.mul(1n+j,1n),S.times_one(1n+j))

# Guarantees: on a live-closed domain, matching the one-piece loss and every destination-class fraction makes the exact Taylor coefficient at every piece offset equal the class calculation, including across refills.
law first_loss_class_coefficient:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~ctx: D
  for ~inside: G.State -> Data
  for ~closed: S.Closed(~D,~choose,~ctx,~inside)
  for ~label: G.State -> Nat
  for ~loss: Nat -> Nat
  for ~rows: Nat -> Nat -> Nat
  for ~width: Nat
  for ~denom_minus_one: Nat
  for ~bounded: @+y: G.State -> inside(y) -> {Nat.is_lt(label(y),width) == True{} : Bool}
  for ~loss_row: @+y: G.State -> inside(y) -> {Nat.mul(S.loss_count(~D,~choose,0n,ctx,y),1n+denom_minus_one) == Nat.mul(loss(label(y)),draws(phase(y))) : Nat}
  for ~live_row: @+y: G.State -> inside(y) -> @+j: Nat -> {Nat.mul(hits(~D,~choose,~label,ctx,y,j),1n+denom_minus_one) == Nat.mul(rows(label(y),j),draws(phase(y))) : Nat}
  for +offset: Nat
  for +x: G.State
  for +m: inside(x)
  ClassCoefficient(~D,~choose,~label,~loss,~rows,~width,~(1n+denom_minus_one),offset,ctx,x)
def first_loss_class_coefficient(D,choose,ctx,inside,closed,label,loss,rows,width,denom_minus_one,bounded,loss_row,live_row,offset,x,m):
  match offset:
    case 0n:
      %Equal.sym(Nat,S.prefix_count(1n,phase(x)),draws(phase(x)),denominator_step(phase(x))) :
        {Nat.mul(S.loss_count(~D,~choose,0n,ctx,x),1n+denom_minus_one) == Nat.mul(loss(label(x)),_) : Nat}
      loss_row(x,m)
    case 1n++n:
      +k = S.next_phase(phase(x))
      +l = Nat.add(1n,denom_minus_one)
      +v = dot(~(j => hits(~D,~choose,~label,ctx,x,j)),~(j => at(~loss,~rows,~width,n,j)),width)
      %advance(phase(x),1n+n) :
        {Nat.mul(S.loss_count(~D,~choose,1n+n,ctx,x),mass(l,1n+n)) == Nat.mul(at(~loss,~rows,~width,1n+n,label(x)),_) : Nat}
      extend_fraction(S.loss_count(~D,~choose,1n+n,ctx,x),v,at(~loss,~rows,~width,1n+n,label(x)),mass(l,n),S.prefix_count(1n+n,k),l,draws(phase(x)),
        step_sum(~D,~choose,~ctx,~inside,~closed,~label,~loss,~rows,~width,~l,~bounded,~n,
          ~(y => local => first_loss_class_coefficient(~D,~choose,~ctx,~inside,~closed,~label,~loss,~rows,~width,~denom_minus_one,~bounded,~loss_row,~live_row,n,y,local)),x,m),
        dot_scaled(~(j => hits(~D,~choose,~label,ctx,x,j)),~(j => rows(label(x),j)),~(j => at(~loss,~rows,~width,n,j)),~l,~draws(phase(x)),~(j => live_row(x,m,j)),width))

def zero_factor(+v: Nat,+k: Nat,zero: {Nat.mul(v,1n+k) == 0n : Nat}) -> {v == 0n : Nat}:
  match v:
    case 0n: {==}
    case 1n++j: Empty.absurd({1n+j == 0n : Nat},S.impossible_zero(Nat.add(k,Nat.mul(j,1n+k)),zero))

def cancel_factor(+a: Nat,+b: Nat,+k: Nat,eq: {Nat.mul(a,1n+k) == Nat.mul(b,1n+k) : Nat}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n++j: Empty.absurd({0n == 1n+j : Nat},S.impossible_zero(Nat.add(k,Nat.mul(j,1n+k)),Equal.sym(Nat,0n,Nat.mul(1n+j,1n+k),eq)))
    case 1n++i 0n: zero_factor(1n+i,k,eq)
    case 1n++i 1n++j: Equal.cong(Nat,Nat,t => 1n+t,i,j,cancel_factor(i,j,k,A.cancel_left(1n+k,Nat.mul(i,1n+k),Nat.mul(j,1n+k),eq)))

def mass_nonzero(+l: Nat,n: Nat,zero: {mass(1n+l,n) == 0n : Nat}) -> Empty:
  match n:
    case 0n: S.impossible_zero(l,zero)
    case 1n++k: mass_nonzero(l,k,zero_factor(mass(1n+l,k),l,zero))

def cancel_mass(+a: Nat,+b: Nat,+w: Nat, nonzero: {w == 0n : Nat} -> Empty,
  equal: {Nat.mul(a,w) == Nat.mul(b,w) : Nat}) -> {a == b : Nat}:
  match w:
    case 0n: Empty.absurd({a == b : Nat},nonzero({==}))
    case 1n++k: cancel_factor(a,b,k,equal)

# Cross multiplication compares the original fractions even when two states
# in one class have different numbers of possible input prefixes.
def same_fraction(+a: Nat,+b: Nat,+dx: Nat,+dy: Nat,+common: Nat,+w: Nat, nonzero: {w == 0n : Nat} -> Empty,
  left: {Nat.mul(a,w) == Nat.mul(common,dx) : Nat},right: {Nat.mul(b,w) == Nat.mul(common,dy) : Nat}) ->
  {Nat.mul(a,dy) == Nat.mul(b,dx) : Nat}:
  cancel_mass(Nat.mul(a,dy),Nat.mul(b,dx),w,nonzero,
    Equal.trans(Nat,Nat.mul(Nat.mul(a,dy),w),Nat.mul(Nat.mul(common,dx),dy),Nat.mul(Nat.mul(b,dx),w),
      Equal.trans(Nat,Nat.mul(Nat.mul(a,dy),w),Nat.mul(Nat.mul(a,w),dy),Nat.mul(Nat.mul(common,dx),dy),swap_tail(a,dy,w),
        Equal.cong(Nat,Nat,t => Nat.mul(t,dy),Nat.mul(a,w),Nat.mul(common,dx),left)),
      Equal.trans(Nat,Nat.mul(Nat.mul(common,dx),dy),Nat.mul(Nat.mul(common,dy),dx),Nat.mul(Nat.mul(b,dx),w),swap_tail(common,dx,dy),
        Equal.sym(Nat,Nat.mul(Nat.mul(b,dx),w),Nat.mul(Nat.mul(common,dy),dx),
          Equal.trans(Nat,Nat.mul(Nat.mul(b,dx),w),Nat.mul(Nat.mul(b,w),dx),Nat.mul(Nat.mul(common,dy),dx),swap_tail(b,dx,w),
            Equal.cong(Nat,Nat,t => Nat.mul(t,dx),Nat.mul(b,w),Nat.mul(common,dy),right))))))

# Guarantees: two states with the same label and the checked class calculation have equal original first-loss fractions at every certified offset.
law first_loss_same_class:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~ctx: D
  for ~label: G.State -> Nat
  for ~loss: Nat -> Nat
  for ~rows: Nat -> Nat -> Nat
  for ~width: Nat
  for ~denom_minus_one: Nat
  for +n: Nat
  for +x: G.State
  for +y: G.State
  for same: {label(y) == label(x) : Nat}
  for left: ClassCoefficient(~D,~choose,~label,~loss,~rows,~width,~(1n+denom_minus_one),n,ctx,x)
  for right: ClassCoefficient(~D,~choose,~label,~loss,~rows,~width,~(1n+denom_minus_one),n,ctx,y)
  {Nat.mul(S.loss_count(~D,~choose,n,ctx,x),S.prefix_count(1n+n,phase(y))) ==
   Nat.mul(S.loss_count(~D,~choose,n,ctx,y),S.prefix_count(1n+n,phase(x))) : Nat}
def first_loss_same_class(D,choose,ctx,label,loss,rows,width,denom_minus_one,n,x,y,same,left,right):
  +w = mass(1n+denom_minus_one,n)
  +dx = S.prefix_count(1n+n,phase(x))
  +dy = S.prefix_count(1n+n,phase(y))
  same_fraction(S.loss_count(~D,~choose,n,ctx,x),S.loss_count(~D,~choose,n,ctx,y),dx,dy,at(~loss,~rows,~width,n,label(x)),w,
    z => mass_nonzero(denom_minus_one,n,z),left,
    Equal.trans(Nat,Nat.mul(S.loss_count(~D,~choose,n,ctx,y),w),Nat.mul(at(~loss,~rows,~width,n,label(y)),dy),
      Nat.mul(at(~loss,~rows,~width,n,label(x)),dy),right,
      Equal.cong(Nat,Nat,c => Nat.mul(at(~loss,~rows,~width,n,c),dy),label(y),label(x),same)))
