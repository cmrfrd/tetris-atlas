import Base
import ../Tetris/Equality.bend as E
import ./Arithmetic.bend as A

# 18. Tetris as a controlled process

# Domain d, feature f and the exact one-bag decision bag(target, board)
# are parameters. A winning set here means a closed subset of d. The
# concrete game and the proof of its monotonicity are separate obligations.
# A class list covering d need only list each feature value once. Extra
# or duplicate IDs do not add boards and only weaken the fuel bound.
#
# Sets are finite lists modulo membership. In particular, the monotonicity
# hypothesis below rules out dependence on ordering or multiplicity.
def Sub(~B: Data, +xs: +List<B>, +ys: +List<B>) -> Type:
  @+b: B -> @+hit: E.Member(B,b,xs) -> E.Member(B,b,ys)

def Test(~C: Data, ~B: Data) -> Type:
  @+ctx: C -> @+b: B -> Bool

def select(~C: Data, ~B: Data, ~p: Test(~C,~B), +ctx: C, xs: +List<B>) -> +List<B>:
  match xs:
    case Nil{}: []
    case Con{+b,rest}: List.filter.put(B,b,select(~C,~B,~p,ctx,rest),p(ctx,b))

def put_hit(~B: Data, +h: B, +rest: +List<B>, bit: Bool, yes: {bit == True{} : Bool}) ->
  E.Member(B,h,List.filter.put(B,h,rest,bit)):
  match bit:
    case False{}: Empty.absurd(E.Member(B,h,rest),A.false_true(yes))
    case True{}: Inl{{==}}

def put_later(~B: Data, +h: B, +rest: +List<B>, bit: Bool, +b: B, later: E.Member(B,b,rest)) ->
  E.Member(B,b,List.filter.put(B,h,rest,bit)):
  match bit:
    case False{}: later
    case True{}: Inr{later}

def keep(~C: Data, ~B: Data, ~p: Test(~C,~B), +ctx: C, +xs: +List<B>, +b: B,
  listed: E.Member(B,b,xs), yes: {p(ctx,b) == True{} : Bool}) ->
  E.Member(B,b,select(~C,~B,~p,ctx,xs)):
  match xs:
    case Nil{}: listed
    case Con{+h,+rest}:
      match listed:
        case Inl{+same}:
          %Equal.sym(B,b,h,same) : E.Member(B,_,select(~C,~B,~p,ctx,Con{h,rest}))
          put_hit(~B,h,select(~C,~B,~p,ctx,rest),p(ctx,h),
            Equal.trans(Bool,p(ctx,h),p(ctx,b),True{},
              Equal.cong(B,Bool,x => p(ctx,x),h,b,Equal.sym(B,b,h,same)),yes))
        case Inr{later}:
          put_later(~B,h,select(~C,~B,~p,ctx,rest),p(ctx,h),b,keep(~C,~B,~p,ctx,rest,b,later,yes))

def unput(~B: Data, +h: B, +rest: +List<B>, bit: Bool, +b: B,
  hit: E.Member(B,b,List.filter.put(B,h,rest,bit))) ->
  Either<&1,&2,{b == h : B} & {bit == True{} : Bool},E.Member(B,b,rest)>:
  match bit:
    case False{}: Inr{hit}
    case True{}:
      match hit:
        case Inl{same}: Inl{(same,{==})}
        case Inr{later}: Inr{later}

def later_pair(~B: Data, +h: B, +rest: +List<B>, +b: B, +bit: Bool,
  pair: E.Member(B,b,rest) & {bit == True{} : Bool}) ->
  E.Member(B,b,Con{h,rest}) & {bit == True{} : Bool}:
  (old,yes) = pair
  (Inr{old},yes)

def selected_at(~C: Data, ~B: Data, ~p: Test(~C,~B), +ctx: C, +h: B, +rest: +List<B>, +b: B,
  found: Either<&1,&2,{b == h : B} & {p(ctx,h) == True{} : Bool},E.Member(B,b,select(~C,~B,~p,ctx,rest))>,
  ih: E.Member(B,b,select(~C,~B,~p,ctx,rest)) -> (E.Member(B,b,rest) & {p(ctx,b) == True{} : Bool})) ->
  E.Member(B,b,Con{h,rest}) & {p(ctx,b) == True{} : Bool}:
  match found:
    case Inl{pair}:
      (+same,yes) = pair
      (Inl{same},Equal.trans(Bool,p(ctx,b),p(ctx,h),True{},Equal.cong(B,Bool,x => p(ctx,x),b,h,same),yes))
    case Inr{later}:
      later_pair(~B,h,rest,b,p(ctx,b),ih(later))

def selected(~C: Data, ~B: Data, ~p: Test(~C,~B), +ctx: C, +xs: +List<B>, +b: B,
  hit: E.Member(B,b,select(~C,~B,~p,ctx,xs))) ->
  E.Member(B,b,xs) & {p(ctx,b) == True{} : Bool}:
  match xs:
    case Nil{}: Empty.absurd(Empty & {p(ctx,b) == True{} : Bool},hit)
    case Con{+h,+rest}:
      selected_at(~C,~B,~p,ctx,h,rest,b,unput(~B,h,select(~C,~B,~p,ctx,rest),p(ctx,h),b,hit),
        later => selected(~C,~B,~p,ctx,rest,b,later))

# A class set is represented by its feature IDs. "boards" projects it
# back to the fixed domain, so a missing board never reappears by aliasing.
def has(ids: +List<Nat>, +id: Nat) -> Bool:
  match ids:
    case Nil{}: False{}
    case Con{h,rest}: Bool.or(Nat.is_eq(id,h),has(rest,id))

def enabled(~B: Data, ~f: B -> Nat, +ids: +List<Nat>, +b: B) -> Bool:
  has(ids,f(b))

def boards(~B: Data, ~d: +List<B>, ~f: B -> Nat, +ids: +List<Nat>) -> +List<B>:
  select(~+List<Nat>,~B,~enabled(~B,~f),ids,d)

def same_nat(+a: Nat,+b: Nat,yes: {Nat.is_eq(a,b) == True{} : Bool}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+k: Empty.absurd({0n == 1n+k : Nat},A.false_true(yes))
    case 1n+k 0n: Empty.absurd({1n+k == 0n : Nat},A.false_true(yes))
    case 1n+k 1n+j: Equal.cong(Nat,Nat,n => 1n+n,k,j,same_nat(k,j,yes))

def reflexive(n: Nat) -> {Nat.is_eq(n,n) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: reflexive(k)

def split_or(+x: Bool,+y: Bool, yes: {Bool.or(x,y) == True{} : Bool}) ->
  Either<&2,&2,{x == True{} : Bool},{y == True{} : Bool}>:
  match x:
    case False{}: Inr{yes}
    case True{}: Inl{{==}}

def id_here(+id: Nat,+h: Nat,+rest: +List<Nat>,
  which: Either<&2,&2,{Nat.is_eq(id,h) == True{} : Bool},{has(rest,id) == True{} : Bool}>,
  ih: {has(rest,id) == True{} : Bool} -> E.Member(Nat,id,rest)) -> E.Member(Nat,id,Con{h,rest}):
  match which:
    case Inl{eq}: Inl{same_nat(id,h,eq)}
    case Inr{yes}: Inr{ih(yes)}

def member_id(+ids: +List<Nat>, +id: Nat, yes: {has(ids,id) == True{} : Bool}) -> E.Member(Nat,id,ids):
  match ids:
    case Nil{}: A.false_true(yes)
    case Con{+h,+rest}:
      id_here(id,h,rest,split_or(Nat.is_eq(id,h),has(rest,id),yes),hit => member_id(rest,id,hit))

def or_later(x: Bool,+y: Bool, yes: {y == True{} : Bool}) -> {Bool.or(x,y) == True{} : Bool}:
  match x:
    case False{}: yes
    case True{}: {==}

def has_id(+ids: +List<Nat>, +id: Nat, hit: E.Member(Nat,id,ids)) -> {has(ids,id) == True{} : Bool}:
  match ids:
    case Nil{}: Empty.absurd({False{} == True{} : Bool},hit)
    case Con{+h,+rest}:
      match hit:
        case Inl{same}:
          %same : {Bool.or(Nat.is_eq(id,_),has(rest,id)) == True{} : Bool}
          %Equal.sym(Bool,Nat.is_eq(id,id),True{},reflexive(id)) : {Bool.or(_,has(rest,id)) == True{} : Bool}
          {==}
        case Inr{later}: or_later(Nat.is_eq(id,h),has(rest,id),has_id(rest,id,later))

def pack(~B: Data, ~d: +List<B>, ~f: B -> Nat, +ids: +List<Nat>, +b: B,
  listed: E.Member(B,b,d), hit: E.Member(Nat,f(b),ids)) -> E.Member(B,b,boards(~B,~d,~f,ids)):
  keep(~+List<Nat>,~B,~enabled(~B,~f),ids,d,b,listed,has_id(ids,f(b),hit))

def both(-X: Type,-Y: Type,-Z: Type,pair: X & Y,use: X -> Y -> Z) -> Z:
  (x,y) = pair
  use(x,y)

def unpack(~B: Data, ~d: +List<B>, ~f: B -> Nat, -Z: Type, +ids: +List<Nat>, +b: B,
  hit: E.Member(B,b,boards(~B,~d,~f,ids)), use: E.Member(B,b,d) -> E.Member(Nat,f(b),ids) -> Z) -> Z:
  both(E.Member(B,b,d),{has(ids,f(b)) == True{} : Bool},Z,
    selected(~+List<Nat>,~B,~enabled(~B,~f),ids,d,b,hit),
    listed => yes => use(listed,member_id(ids,f(b),yes)))

def Covers(~B: Data, ~d: +List<B>, ~f: B -> Nat, +ids: +List<Nat>) -> Type:
  @+b: B -> E.Member(B,b,d) -> E.Member(Nat,f(b),ids)

def Bag(~B: Data) -> Type:
  Test(~+List<B>,~B)

# Nested targets remain nested after applying the two tests. Using
# the same test twice gives ordinary monotonicity.
def Preserves(~B: Data, ~bag: Bag(~B), ~other: Bag(~B)) -> Type:
  @+xs: +List<B> -> @+ys: +List<B> -> Sub(~B,xs,ys) ->
  @+b: B -> {bag(xs,b) == True{} : Bool} -> {other(ys,b) == True{} : Bool}

def Monotone(~B: Data, ~bag: Bag(~B)) -> Type:
  Preserves(~B,~bag,~bag)

def Closed(~B: Data, ~bag: Bag(~B), +xs: +List<B>) -> Type:
  @+b: B -> E.Member(B,b,xs) -> {bag(xs,b) == True{} : Bool}

def Union(~B: Data, ~d: +List<B>, ~f: B -> Nat, +xs: +List<B>) -> Type:
  @+a: B -> @+b: B -> E.Member(B,a,xs) -> E.Member(B,b,d) -> {f(a) == f(b) : Nat} -> E.Member(B,b,xs)

def Refines(~B: Data, ~d: +List<B>, ~fine: B -> Nat, ~coarse: B -> Nat) -> Type:
  @+a: B -> @+b: B -> E.Member(B,a,d) -> E.Member(B,b,d) ->
  {fine(a) == fine(b) : Nat} -> {coarse(a) == coarse(b) : Nat}

# The lower test looks for a failing member and vetoes its whole class.
# The upper test instead needs a successful member. In both tests "bag"
# sees the very same target boards and the full concrete source board.
type Mode is Data:
  Lower{}
  Upper{}

def polarity(m: Mode, bit: Bool) -> Bool:
  match m:
    case Lower{}: Bool.not(bit)
    case Upper{}: bit

type Query<-B: Data> is Data:
  Query{target: +List<B>, id: Nat}

def matches(~B: Data, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode, +q: Query<B>, +b: B) -> Bool:
  Query{xs,id} = q
  Bool.and(Nat.is_eq(f(b),id),polarity(m,bag(xs,b)))

def nonempty(~B: Data, xs: +List<B>) -> Bool:
  match xs:
    case Nil{}: False{}
    case Con{h,rest}: True{}

def witnesses(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode,
  +xs: +List<B>, +id: Nat) -> +List<B>:
  select(~Query<B>,~B,~matches(~B,~f,~bag,~m),Query{xs,id},d)

def approve(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode,
  +xs: +List<B>, +id: Nat) -> Bool:
  polarity(m,nonempty(~B,witnesses(~B,~d,~f,~bag,~m,xs,id)))

def step(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode, +ids: +List<Nat>) -> +List<Nat>:
  select(~+List<B>,~Nat,~approve(~B,~d,~f,~bag,~m),boards(~B,~d,~f,ids),ids)

def iterate(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode, +ids: +List<Nat>, n: Nat) -> +List<Nat>:
  match n:
    case 0n: ids
    case 1n+k: step(~B,~d,~f,~bag,~m,iterate(~B,~d,~f,~bag,~m,ids,k))

def region(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode, +ids: +List<Nat>, n: Nat) -> +List<B>:
  boards(~B,~d,~f,iterate(~B,~d,~f,~bag,~m,ids,n))

def present(~B: Data, +xs: +List<B>, +b: B, hit: E.Member(B,b,xs)) -> {nonempty(~B,xs) == True{} : Bool}:
  match xs:
    case Nil{}: Empty.absurd({False{} == True{} : Bool},hit)
    case Con{h,rest}: {==}

def introduce(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode,
  +xs: +List<B>, +id: Nat, +b: B, listed: E.Member(B,b,d), same: {f(b) == id : Nat},
  good: {polarity(m,bag(xs,b)) == True{} : Bool}) ->
  {nonempty(~B,witnesses(~B,~d,~f,~bag,~m,xs,id)) == True{} : Bool}:
  %same : {nonempty(~B,witnesses(~B,~d,~f,~bag,~m,xs,_)) == True{} : Bool}
  present(~B,witnesses(~B,~d,~f,~bag,~m,xs,f(b)),b,
    keep(~Query<B>,~B,~matches(~B,~f,~bag,~m),Query{xs,f(b)},d,b,listed,
      Equal.trans(Bool,Bool.and(Nat.is_eq(f(b),f(b)),polarity(m,bag(xs,b))),polarity(m,bag(xs,b)),True{},
        Equal.cong(Bool,Bool,x => Bool.and(x,polarity(m,bag(xs,b))),Nat.is_eq(f(b),f(b)),True{},reflexive(f(b))),good)))

def use_first(~B: Data, -Z: Type, +xs: +List<B>, yes: {nonempty(~B,xs) == True{} : Bool},
  use: @+b: B -> E.Member(B,b,xs) -> Z) -> Z:
  match xs:
    case Nil{}: Empty.absurd(Z,A.false_true(yes))
    case Con{+h,+rest}: use(h,Inl{{==}})

def and_cases(-Z: Type,+x: Bool,+y: Bool,yes: {Bool.and(x,y) == True{} : Bool},
  use: {x == True{} : Bool} -> {y == True{} : Bool} -> Z) -> Z:
  match x:
    case False{}: Empty.absurd(Z,A.false_true(yes))
    case True{}: use({==},yes)

def unmatch(-Z: Type, +a: Nat, +id: Nat, +bit: Bool, yes: {Bool.and(Nat.is_eq(a,id),bit) == True{} : Bool},
  use: {a == id : Nat} -> {bit == True{} : Bool} -> Z) -> Z:
  and_cases(Z,Nat.is_eq(a,id),bit,yes,eq => good => use(same_nat(a,id,eq),good))

def extract(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode,
  -Z: Type, +xs: +List<B>, +id: Nat,
  yes: {nonempty(~B,witnesses(~B,~d,~f,~bag,~m,xs,id)) == True{} : Bool},
  use: @+b: B -> @+peer: E.Member(B,b,d) -> {f(b) == id : Nat} -> {polarity(m,bag(xs,b)) == True{} : Bool} -> Z) -> Z:
  use_first(~B,Z,witnesses(~B,~d,~f,~bag,~m,xs,id),yes,b => hit =>
    both(E.Member(B,b,d),{matches(~B,~f,~bag,~m,Query{xs,id},b) == True{} : Bool},Z,
      selected(~Query<B>,~B,~matches(~B,~f,~bag,~m),Query{xs,id},d,b,hit),
      listed => good => unmatch(Z,f(b),id,polarity(m,bag(xs,b)),good,use(b,listed))))

def clash(+bit: Bool, yes: {bit == True{} : Bool}, no: {Bool.not(bit) == True{} : Bool}) -> Empty:
  match bit:
    case False{}: A.false_true(yes)
    case True{}: A.false_true(no)

def positive(+bit: Bool, reject: {Bool.not(bit) == True{} : Bool} -> Empty) -> {bit == True{} : Bool}:
  match bit:
    case False{}: Empty.absurd({False{} == True{} : Bool},reject({==}))
    case True{}: {==}

def negative(+bit: Bool, reject: {bit == True{} : Bool} -> Empty) -> {Bool.not(bit) == True{} : Bool}:
  match bit:
    case False{}: {==}
    case True{}: Empty.absurd({False{} == True{} : Bool},reject({==}))

def lower_intro(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), +xs: +List<B>, +id: Nat,
  all: @+b: B -> @+peer: E.Member(B,b,d) -> {f(b) == id : Nat} -> {bag(xs,b) == True{} : Bool}) ->
  {approve(~B,~d,~f,~bag,~Lower{},xs,id) == True{} : Bool}:
  negative(nonempty(~B,witnesses(~B,~d,~f,~bag,~Lower{},xs,id)),yes =>
    extract(~B,~d,~f,~bag,~Lower{},Empty,xs,id,yes,
      b => listed => same => no => clash(bag(xs,b),all(b,listed,same),no)))

def lower_at(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), +xs: +List<B>, +id: Nat,
  yes: {approve(~B,~d,~f,~bag,~Lower{},xs,id) == True{} : Bool}, +b: B,
  listed: E.Member(B,b,d), same: {f(b) == id : Nat}) -> {bag(xs,b) == True{} : Bool}:
  positive(bag(xs,b),no =>
    clash(nonempty(~B,witnesses(~B,~d,~f,~bag,~Lower{},xs,id)),
      introduce(~B,~d,~f,~bag,~Lower{},xs,id,b,listed,same,no),yes))

# Read or construct membership after one update, on concrete boards.
def inspect(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode,
  -Z: Type, +ids: +List<Nat>, +b: B, hit: E.Member(B,b,boards(~B,~d,~f,step(~B,~d,~f,~bag,~m,ids))),
  use: @+old: E.Member(B,b,boards(~B,~d,~f,ids)) ->
       {approve(~B,~d,~f,~bag,~m,boards(~B,~d,~f,ids),f(b)) == True{} : Bool} -> Z) -> Z:
  +xs = boards(~B,~d,~f,ids)
  unpack(~B,~d,~f,Z,step(~B,~d,~f,~bag,~m,ids),b,hit,listed => kept =>
    both(E.Member(Nat,f(b),ids),{approve(~B,~d,~f,~bag,~m,xs,f(b)) == True{} : Bool},Z,
      selected(~+List<B>,~Nat,~approve(~B,~d,~f,~bag,~m),xs,ids,f(b),kept),
      old => yes => use(pack(~B,~d,~f,ids,b,listed,old),yes)))

def retain(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode,
  +ids: +List<Nat>, +b: B, hit: E.Member(B,b,boards(~B,~d,~f,ids)),
  yes: {approve(~B,~d,~f,~bag,~m,boards(~B,~d,~f,ids),f(b)) == True{} : Bool}) ->
  E.Member(B,b,boards(~B,~d,~f,step(~B,~d,~f,~bag,~m,ids))):
  +next = step(~B,~d,~f,~bag,~m,ids)
  unpack(~B,~d,~f,E.Member(B,b,boards(~B,~d,~f,next)),ids,b,hit,listed => old =>
    pack(~B,~d,~f,next,b,listed,
      keep(~+List<B>,~Nat,~approve(~B,~d,~f,~bag,~m),boards(~B,~d,~f,ids),ids,f(b),old,yes)))

# Guarantees: both updates remove boards only, even for a nonmonotone test.
# Why it matters: a witnessed elimination persists at every later round.
law viability_shrinks:
  for ~B: Data
  for ~d: +List<B>
  for ~f: B -> Nat
  for ~bag: Bag(~B)
  for ~m: Mode
  for +ids: +List<Nat>
  Sub(~B,boards(~B,~d,~f,step(~B,~d,~f,~bag,~m,ids)),boards(~B,~d,~f,ids))
def viability_shrinks(B,d,f,bag,m,ids):
  b => hit => inspect(~B,~d,~f,~bag,~m,E.Member(B,b,boards(~B,~d,~f,ids)),ids,b,hit,old => yes => old)

def inside(~B: Data, ~d: +List<B>, ~f: B -> Nat,+ids: +List<Nat>) ->
  Sub(~B,boards(~B,~d,~f,ids),d):
  b => hit => unpack(~B,~d,~f,E.Member(B,b,d),ids,b,hit,listed => kept => listed)

def transport(+ids: +List<Nat>,+i: Nat,+j: Nat,same: {i == j : Nat},hit: E.Member(Nat,i,ids)) ->
  E.Member(Nat,j,ids):
  %same : E.Member(Nat,_,ids)
  hit

# Guarantees: every selected region contains the whole class of each member.
# Why it matters: closure of a lower result certifies a union in this partition.
law viability_union:
  for ~B: Data
  for ~d: +List<B>
  for ~f: B -> Nat
  for +ids: +List<Nat>
  Union(~B,~d,~f,boards(~B,~d,~f,ids))
def viability_union(B,d,f,ids):
  a => b => hit => listed => same =>
    unpack(~B,~d,~f,E.Member(B,b,boards(~B,~d,~f,ids)),ids,a,hit,in_d => kept =>
      pack(~B,~d,~f,ids,b,listed,transport(ids,f(a),f(b),same,kept)))

# Guarantees: every closed union inside the initial region survives every lower round.
# Why it matters: removing a board excludes every closed union containing it.
law viability_lower_maximal:
  for ~B: Data
  for ~d: +List<B>
  for ~f: B -> Nat
  for ~bag: Bag(~B)
  for ~mono: Monotone(~B,~bag)
  for ~k: +List<B>
  for ~closed: Closed(~B,~bag,k)
  for ~whole: Union(~B,~d,~f,k)
  for ~ids: +List<Nat>
  for ~initial: Sub(~B,k,boards(~B,~d,~f,ids))
  for +n: Nat
  Sub(~B,k,region(~B,~d,~f,~bag,~Lower{},ids,n))
def viability_lower_maximal(B,d,f,bag,mono,k,closed,whole,ids,initial,n):
  match n:
    case 0n: initial
    case 1n++j:
      +previous = iterate(~B,~d,~f,~bag,~Lower{},ids,j)
      +xs = boards(~B,~d,~f,previous)
      a => hit => retain(~B,~d,~f,~bag,~Lower{},previous,a,
        viability_lower_maximal(~B,~d,~f,~bag,~mono,~k,~closed,~whole,~ids,~initial,j,a,hit),
        lower_intro(~B,~d,~f,~bag,xs,f(a),b => listed => same =>
          mono(k,xs,viability_lower_maximal(~B,~d,~f,~bag,~mono,~k,~closed,~whole,~ids,~initial,j),
            b,closed(b,whole(a,b,hit,listed,Equal.sym(Nat,f(b),f(a),same))))))

# Guarantees: every closed set in the domain survives every upper round from full coverage.
# Why it matters: the set may meet a retained class in just one winning board.
law viability_upper_bound:
  for ~B: Data
  for ~d: +List<B>
  for ~f: B -> Nat
  for ~bag: Bag(~B)
  for ~mono: Monotone(~B,~bag)
  for ~k: +List<B>
  for ~closed: Closed(~B,~bag,k)
  for ~within: Sub(~B,k,d)
  for ~ids: +List<Nat>
  for ~cover: Covers(~B,~d,~f,ids)
  for +n: Nat
  Sub(~B,k,region(~B,~d,~f,~bag,~Upper{},ids,n))
def viability_upper_bound(B,d,f,bag,mono,k,closed,within,ids,cover,n):
  match n:
    case 0n: b => hit => pack(~B,~d,~f,ids,b,within(b,hit),cover(b,within(b,hit)))
    case 1n++j:
      +previous = iterate(~B,~d,~f,~bag,~Upper{},ids,j)
      +xs = boards(~B,~d,~f,previous)
      b => hit => retain(~B,~d,~f,~bag,~Upper{},previous,b,
        viability_upper_bound(~B,~d,~f,~bag,~mono,~k,~closed,~within,~ids,~cover,j,b,hit),
        introduce(~B,~d,~f,~bag,~Upper{},xs,f(b),b,within(b,hit),{==},
          mono(k,xs,viability_upper_bound(~B,~d,~f,~bag,~mono,~k,~closed,~within,~ids,~cover,j),
            b,closed(b,hit))))

# Guarantees: a lower region preserved by its update is closed under the concrete bag predicate.
# Why it matters: membership alone during an unfinished lower run is insufficient.
law viability_lower_closed:
  for ~B: Data
  for ~d: +List<B>
  for ~f: B -> Nat
  for ~bag: Bag(~B)
  for +ids: +List<Nat>
  for stable: Sub(~B,boards(~B,~d,~f,ids),boards(~B,~d,~f,step(~B,~d,~f,~bag,~Lower{},ids)))
  Closed(~B,~bag,boards(~B,~d,~f,ids))
def viability_lower_closed(B,d,f,bag,ids,stable):
  +xs = boards(~B,~d,~f,ids)
  b => hit => inspect(~B,~d,~f,~bag,~Lower{},{bag(xs,b) == True{} : Bool},ids,b,stable(b,hit),
    old => yes => lower_at(~B,~d,~f,~bag,xs,f(b),yes,b,inside(~B,~d,~f,ids,b,old),{==}))

# Stabilization needs no assumptions on the test. Filtering preserves the
# whole list or strictly decreases its length, even with repeated IDs.
def size(ids: +List<Nat>) -> Nat:
  List.length(&2,Nat,ids)

def Le(+a: Nat,+b: Nat) -> Data:
  {Nat.is_le(a,b) == True{} : Bool}

def Progress(+before: +List<Nat>,+after: +List<Nat>) -> Data:
  Either<&2,&2,{before == after : +List<Nat>},Le(1n+size(after),size(before))>

def progress_cons(+id: Nat, +rest: +List<Nat>, +next: +List<Nat>, bit: Bool, ih: Progress(rest,next)) ->
  Progress(Con{id,rest},List.filter.put(Nat,id,next,bit)):
  match bit ih:
    case True{} Inl{same}:
      Inl{Equal.cong(+List<Nat>,+List<Nat>,xs => Con{id,xs},rest,next,same)}
    case True{} Inr{less}: Inr{less}
    case False{} Inl{same}:
      Inr{A.le_right(size(next),size(next),size(rest),
        Equal.cong(+List<Nat>,Nat,size,next,rest,Equal.sym(+List<Nat>,rest,next,same)),A.le_refl(size(next)))}
    case False{} Inr{less}:
      Inr{A.le_trans(size(next),1n+size(next),size(rest),A.le_step(size(next),size(next),A.le_refl(size(next))),less)}

def progress(~C: Data, ~test: Test(~C,~Nat), +ctx: C, +ids: +List<Nat>) ->
  Progress(ids,select(~C,~Nat,~test,ctx,ids)):
  match ids:
    case Nil{}: Inl{{==}}
    case Con{+id,+rest}:
      progress_cons(id,rest,select(~C,~Nat,~test,ctx,rest),test(ctx,id),progress(~C,~test,ctx,rest))

def Stable(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode, +ids: +List<Nat>) -> Data:
  {ids == step(~B,~d,~f,~bag,~m,ids) : +List<Nat>}

def shift(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode,
  +ids: +List<Nat>, +n: Nat) ->
  {iterate(~B,~d,~f,~bag,~m,step(~B,~d,~f,~bag,~m,ids),n) ==
   iterate(~B,~d,~f,~bag,~m,ids,1n+n) : +List<Nat>}:
  match n:
    case 0n: {==}
    case 1n++j:
      Equal.cong(+List<Nat>,+List<Nat>,xs => step(~B,~d,~f,~bag,~m,xs),
        iterate(~B,~d,~f,~bag,~m,step(~B,~d,~f,~bag,~m,ids),j),
        iterate(~B,~d,~f,~bag,~m,ids,1n+j),shift(~B,~d,~f,~bag,~m,ids,j))

def stays(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode,
  +ids: +List<Nat>, +n: Nat, stable: Stable(~B,~d,~f,~bag,~m,ids)) ->
  Stable(~B,~d,~f,~bag,~m,iterate(~B,~d,~f,~bag,~m,ids,n)):
  match n:
    case 0n: stable
    case 1n++j:
      +xs = iterate(~B,~d,~f,~bag,~m,ids,j)
      Equal.cong(+List<Nat>,+List<Nat>,ys => step(~B,~d,~f,~bag,~m,ys),
        xs,step(~B,~d,~f,~bag,~m,xs),stays(~B,~d,~f,~bag,~m,ids,j,stable))

def advance(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode,
  +ids: +List<Nat>, +n: Nat, enough: Le(size(ids),1n+n),
  change: Progress(ids,step(~B,~d,~f,~bag,~m,ids)),
  ih: Le(size(step(~B,~d,~f,~bag,~m,ids)),n) ->
    Stable(~B,~d,~f,~bag,~m,iterate(~B,~d,~f,~bag,~m,step(~B,~d,~f,~bag,~m,ids),n))) ->
  Stable(~B,~d,~f,~bag,~m,iterate(~B,~d,~f,~bag,~m,ids,1n+n)):
  match change:
    case Inl{same}: stays(~B,~d,~f,~bag,~m,ids,1n+n,same)
    case Inr{less}:
      %shift(~B,~d,~f,~bag,~m,ids,n) : Stable(~B,~d,~f,~bag,~m,_)
      ih(A.le_trans(1n+size(step(~B,~d,~f,~bag,~m,ids)),size(ids),1n+n,less,enough))

# Guarantees: each update stabilizes by the length of the starting class list.
# Why it matters: listing each nonempty ID once gives a bound of exactly the class count.
law viability_stabilizes:
  for ~B: Data
  for ~d: +List<B>
  for ~f: B -> Nat
  for ~bag: Bag(~B)
  for ~m: Mode
  for +n: Nat
  for +ids: +List<Nat>
  for enough: Le(size(ids),n)
  Stable(~B,~d,~f,~bag,~m,iterate(~B,~d,~f,~bag,~m,ids,n))
def viability_stabilizes(B,d,f,bag,m,n,ids,enough):
  match n:
    case 0n:
      match ids:
        case Nil{}: {==}
        case Con{+id,+rest}:
          Empty.absurd(Stable(~B,~d,~f,~bag,~m,Con{id,rest}),A.false_true(enough))
    case 1n++j:
      advance(~B,~d,~f,~bag,~m,ids,j,enough,
        progress(~+List<B>,~approve(~B,~d,~f,~bag,~m),boards(~B,~d,~f,ids),ids),
        bound => viability_stabilizes(~B,~d,~f,~bag,~m,j,step(~B,~d,~f,~bag,~m,ids),bound))

def stable_sub(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode,
  +ids: +List<Nat>, stable: Stable(~B,~d,~f,~bag,~m,ids)) ->
  Sub(~B,boards(~B,~d,~f,ids),boards(~B,~d,~f,step(~B,~d,~f,~bag,~m,ids))):
  %stable : Sub(~B,boards(~B,~d,~f,ids),boards(~B,~d,~f,_))
  b => hit => hit

# Guarantees: the completed lower iteration is a closed union, possibly empty.
# Why it matters: together with maximality this gives the greatest such union under full coverage.
law viability_lower_complete:
  for ~B: Data
  for ~d: +List<B>
  for ~f: B -> Nat
  for ~bag: Bag(~B)
  for +ids: +List<Nat>
  Closed(~B,~bag,region(~B,~d,~f,~bag,~Lower{},ids,size(ids)))
def viability_lower_complete(B,d,f,bag,ids):
  viability_lower_closed(~B,~d,~f,~bag,iterate(~B,~d,~f,~bag,~Lower{},ids,size(ids)),
    stable_sub(~B,~d,~f,~bag,~Lower{},iterate(~B,~d,~f,~bag,~Lower{},ids,size(ids)),
      viability_stabilizes(~B,~d,~f,~bag,~Lower{},size(ids),ids,A.le_refl(size(ids)))))

# Compare at board level. A successful class test transfers if we can
# transport its witnesses into the second test on every larger target.
def Transfers(~B: Data, ~d: +List<B>, ~bag: Bag(~B), ~other: Bag(~B),
  ~f: B -> Nat, ~m: Mode, ~g: B -> Nat, ~o: Mode) -> Type:
  @+xs: +List<B> -> @+ys: +List<B> -> Sub(~B,xs,ys) ->
  @+a: B -> E.Member(B,a,d) ->
  {approve(~B,~d,~f,~bag,~m,xs,f(a)) == True{} : Bool} ->
  {approve(~B,~d,~g,~other,~o,ys,g(a)) == True{} : Bool}

def lower_link(~B: Data, ~d: +List<B>, ~bag: Bag(~B), ~other: Bag(~B), ~coarse: B -> Nat, ~fine: B -> Nat,
  mono: Preserves(~B,~bag,~other), refines: Refines(~B,~d,~fine,~coarse)) ->
  Transfers(~B,~d,~bag,~other,~coarse,~Lower{},~fine,~Lower{}):
  xs => ys => sub => a => listed => yes =>
    lower_intro(~B,~d,~fine,~other,ys,fine(a),b => peer => same =>
      mono(xs,ys,sub,b,lower_at(~B,~d,~coarse,~bag,xs,coarse(a),yes,b,peer,
        refines(b,a,peer,listed,same))))

def upper_link(~B: Data, ~d: +List<B>, ~bag: Bag(~B), ~other: Bag(~B), ~coarse: B -> Nat, ~fine: B -> Nat,
  mono: Preserves(~B,~bag,~other), refines: Refines(~B,~d,~fine,~coarse)) ->
  Transfers(~B,~d,~bag,~other,~fine,~Upper{},~coarse,~Upper{}):
  xs => ys => sub => a => listed => yes =>
    extract(~B,~d,~fine,~bag,~Upper{},{approve(~B,~d,~coarse,~other,~Upper{},ys,coarse(a)) == True{} : Bool},
      xs,fine(a),yes,b => peer => same => good =>
        introduce(~B,~d,~coarse,~other,~Upper{},ys,coarse(a),b,peer,refines(b,a,peer,listed,same),
          mono(xs,ys,sub,b,good)))

# Guarantees: finer classes and a more permissive test expand the lower bound at each round.
# Why it matters: a split can remove a failing peer without removing a successful board.
law viability_refine_lower:
  for ~B: Data
  for ~d: +List<B>
  for ~bag: Bag(~B)
  for ~other: Bag(~B)
  for ~mono: Preserves(~B,~bag,~other)
  for ~coarse: B -> Nat
  for ~fine: B -> Nat
  for ~refines: Refines(~B,~d,~fine,~coarse)
  for ~right: +List<Nat>
  for ~cover: Covers(~B,~d,~fine,right)
  for +left: +List<Nat>
  for +n: Nat
  Sub(~B,region(~B,~d,~coarse,~bag,~Lower{},left,n),region(~B,~d,~fine,~other,~Lower{},right,n))
def viability_refine_lower(B,d,bag,other,mono,coarse,fine,refines,right,cover,left,n):
  match n:
    case 0n:
      b => hit => pack(~B,~d,~fine,right,b,inside(~B,~d,~coarse,left,b,hit),cover(b,inside(~B,~d,~coarse,left,b,hit)))
    case 1n++j:
      +x = iterate(~B,~d,~coarse,~bag,~Lower{},left,j)
      +y = iterate(~B,~d,~fine,~other,~Lower{},right,j)
      a => hit => inspect(~B,~d,~coarse,~bag,~Lower{},E.Member(B,a,region(~B,~d,~fine,~other,~Lower{},right,1n+j)),x,a,hit,
        old => yes => retain(~B,~d,~fine,~other,~Lower{},y,a,
          viability_refine_lower(~B,~d,~bag,~other,~mono,~coarse,~fine,~refines,~right,~cover,left,j,a,old),
          lower_link(~B,~d,~bag,~other,~coarse,~fine,mono,refines,
            boards(~B,~d,~coarse,x),boards(~B,~d,~fine,y),
            viability_refine_lower(~B,~d,~bag,~other,~mono,~coarse,~fine,~refines,~right,~cover,left,j),
            a,inside(~B,~d,~coarse,x,a,old),yes)))

# Guarantees: coarser classes and a more permissive test expand the upper bound at each round.
# Why it matters: a successful fine witness must also witness its coarse parent.
law viability_refine_upper:
  for ~B: Data
  for ~d: +List<B>
  for ~bag: Bag(~B)
  for ~other: Bag(~B)
  for ~mono: Preserves(~B,~bag,~other)
  for ~coarse: B -> Nat
  for ~fine: B -> Nat
  for ~refines: Refines(~B,~d,~fine,~coarse)
  for ~right: +List<Nat>
  for ~cover: Covers(~B,~d,~coarse,right)
  for +left: +List<Nat>
  for +n: Nat
  Sub(~B,region(~B,~d,~fine,~bag,~Upper{},left,n),region(~B,~d,~coarse,~other,~Upper{},right,n))
def viability_refine_upper(B,d,bag,other,mono,coarse,fine,refines,right,cover,left,n):
  match n:
    case 0n:
      b => hit => pack(~B,~d,~coarse,right,b,inside(~B,~d,~fine,left,b,hit),cover(b,inside(~B,~d,~fine,left,b,hit)))
    case 1n++j:
      +x = iterate(~B,~d,~fine,~bag,~Upper{},left,j)
      +y = iterate(~B,~d,~coarse,~other,~Upper{},right,j)
      a => hit => inspect(~B,~d,~fine,~bag,~Upper{},E.Member(B,a,region(~B,~d,~coarse,~other,~Upper{},right,1n+j)),x,a,hit,
        old => yes => retain(~B,~d,~coarse,~other,~Upper{},y,a,
          viability_refine_upper(~B,~d,~bag,~other,~mono,~coarse,~fine,~refines,~right,~cover,left,j,a,old),
          upper_link(~B,~d,~bag,~other,~coarse,~fine,mono,refines,
            boards(~B,~d,~fine,x),boards(~B,~d,~coarse,y),
            viability_refine_upper(~B,~d,~bag,~other,~mono,~coarse,~fine,~refines,~right,~cover,left,j),
            a,inside(~B,~d,~fine,x,a,old),yes)))

# Run comparison again, starting the left-hand side at its own fixed
# point. This allows unrelated stopping times for the two partitions.
def finish(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode, +ids: +List<Nat>) -> +List<Nat>:
  iterate(~B,~d,~f,~bag,~m,ids,size(ids))

def result(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode, +ids: +List<Nat>) -> +List<B>:
  boards(~B,~d,~f,finish(~B,~d,~f,~bag,~m,ids))

def restart(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode, +ids: +List<Nat>, +n: Nat,
  stable: Stable(~B,~d,~f,~bag,~m,ids)) ->
  {ids == iterate(~B,~d,~f,~bag,~m,ids,n) : +List<Nat>}:
  match n:
    case 0n: {==}
    case 1n++j:
      +eq = stable
      %restart(~B,~d,~f,~bag,~m,ids,j,eq) : {ids == step(~B,~d,~f,~bag,~m,_) : +List<Nat>}
      eq

def completed_left(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B), ~m: Mode,
  +ids: +List<Nat>, +n: Nat, +ys: +List<B>,
  sub: Sub(~B,region(~B,~d,~f,~bag,~m,finish(~B,~d,~f,~bag,~m,ids),n),ys)) ->
  Sub(~B,result(~B,~d,~f,~bag,~m,ids),ys):
  +x = finish(~B,~d,~f,~bag,~m,ids)
  %Equal.sym(+List<Nat>,x,iterate(~B,~d,~f,~bag,~m,x,n),
    restart(~B,~d,~f,~bag,~m,x,n,viability_stabilizes(~B,~d,~f,~bag,~m,size(ids),ids,A.le_refl(size(ids))))) :
    Sub(~B,boards(~B,~d,~f,_),ys)
  sub

# Guarantees: at their own class counts the finer lower grows and the finer upper shrinks.
# Why it matters: a split can change the number of rounds needed for stabilization.
law viability_refine_completed:
  for ~B: Data
  for ~d: +List<B>
  for ~bag: Bag(~B)
  for ~mono: Monotone(~B,~bag)
  for ~coarse: B -> Nat
  for ~fine: B -> Nat
  for ~refines: Refines(~B,~d,~fine,~coarse)
  for ~c: +List<Nat>
  for ~fc: Covers(~B,~d,~coarse,c)
  for ~s: +List<Nat>
  for ~fs: Covers(~B,~d,~fine,s)
  Sub(~B,result(~B,~d,~coarse,~bag,~Lower{},c),result(~B,~d,~fine,~bag,~Lower{},s)) &
  Sub(~B,result(~B,~d,~fine,~bag,~Upper{},s),result(~B,~d,~coarse,~bag,~Upper{},c))
def viability_refine_completed(B,d,bag,mono,coarse,fine,refines,c,fc,s,fs):
  (completed_left(~B,~d,~coarse,~bag,~Lower{},c,size(s),result(~B,~d,~fine,~bag,~Lower{},s),
    viability_refine_lower(~B,~d,~bag,~bag,~mono,~coarse,~fine,~refines,~s,~fs,
      finish(~B,~d,~coarse,~bag,~Lower{},c),size(s))),
   completed_left(~B,~d,~fine,~bag,~Upper{},s,size(c),result(~B,~d,~coarse,~bag,~Upper{},c),
    viability_refine_upper(~B,~d,~bag,~bag,~mono,~coarse,~fine,~refines,~c,~fc,
      finish(~B,~d,~fine,~bag,~Upper{},s),size(c))))

# Exactness on singleton fibres is local. Both tests then check the
# concrete board itself, even on a target unrelated to the iteration.
def Singleton(~B: Data, ~d: +List<B>, ~f: B -> Nat) -> Type:
  @+a: B -> @+b: B -> E.Member(B,a,d) -> E.Member(B,b,d) -> {f(a) == f(b) : Nat} -> {a == b : B}

def agree(+x: Bool,+y: Bool, forward: {x == True{} : Bool} -> {y == True{} : Bool},
  back: {y == True{} : Bool} -> {x == True{} : Bool}) -> {x == y : Bool}:
  match x y:
    case True{} True{}: {==}
    case True{} False{}: Equal.sym(Bool,False{},True{},forward({==}))
    case False{} True{}: back({==})
    case False{} False{}: {==}

def move_test(~B: Data, ~bag: Bag(~B), +xs: +List<B>, +a: B, +b: B,
  same: {a == b : B}, good: {bag(xs,a) == True{} : Bool}) -> {bag(xs,b) == True{} : Bool}:
  %same : {bag(xs,_) == True{} : Bool}
  good

# Guarantees: with singleton classes the lower condition is the exact concrete bag test.
# Why it matters: no other board can veto a passing member.
law viability_singleton_lower:
  for ~B: Data
  for ~d: +List<B>
  for ~f: B -> Nat
  for ~bag: Bag(~B)
  for single: Singleton(~B,~d,~f)
  for +xs: +List<B>
  for +a: B
  for +listed: E.Member(B,a,d)
  {approve(~B,~d,~f,~bag,~Lower{},xs,f(a)) == bag(xs,a) : Bool}
def viability_singleton_lower(B,d,f,bag,single,xs,a,listed):
  agree(approve(~B,~d,~f,~bag,~Lower{},xs,f(a)),bag(xs,a),
    yes => lower_at(~B,~d,~f,~bag,xs,f(a),yes,a,listed,{==}),
    good => lower_intro(~B,~d,~f,~bag,xs,f(a),b => peer => same =>
      move_test(~B,~bag,xs,a,b,Equal.sym(B,b,a,single(b,a,peer,listed,same)),good)))

# Guarantees: with singleton classes the upper condition is the exact concrete bag test.
# Why it matters: no other board can rescue a failing member.
law viability_singleton_upper:
  for ~B: Data
  for ~d: +List<B>
  for ~f: B -> Nat
  for ~bag: Bag(~B)
  for single: Singleton(~B,~d,~f)
  for +xs: +List<B>
  for +a: B
  for +listed: E.Member(B,a,d)
  {approve(~B,~d,~f,~bag,~Upper{},xs,f(a)) == bag(xs,a) : Bool}
def viability_singleton_upper(B,d,f,bag,single,xs,a,listed):
  agree(approve(~B,~d,~f,~bag,~Upper{},xs,f(a)),bag(xs,a),
    yes => extract(~B,~d,~f,~bag,~Upper{},{bag(xs,a) == True{} : Bool},xs,f(a),yes,
      b => peer => same => good => move_test(~B,~bag,xs,b,a,single(b,a,peer,listed,same),good)),
    good => introduce(~B,~d,~f,~bag,~Upper{},xs,f(a),a,listed,{==},good))

def singleton_closed(~B: Data, ~d: +List<B>, ~f: B -> Nat, ~bag: Bag(~B),
  single: Singleton(~B,~d,~f), +ids: +List<Nat>) ->
  Closed(~B,~bag,result(~B,~d,~f,~bag,~Upper{},ids)):
  +x = finish(~B,~d,~f,~bag,~Upper{},ids)
  +xs = boards(~B,~d,~f,x)
  b => hit => inspect(~B,~d,~f,~bag,~Upper{},{bag(xs,b) == True{} : Bool},x,b,
    stable_sub(~B,~d,~f,~bag,~Upper{},x,
      viability_stabilizes(~B,~d,~f,~bag,~Upper{},size(ids),ids,A.le_refl(size(ids))),b,hit),
    old => yes => Equal.trans(Bool,bag(xs,b),approve(~B,~d,~f,~bag,~Upper{},xs,f(b)),True{},
      Equal.sym(Bool,approve(~B,~d,~f,~bag,~Upper{},xs,f(b)),bag(xs,b),
        viability_singleton_upper(~B,~d,~f,~bag,single,xs,b,inside(~B,~d,~f,x,b,old))),yes))

def unpack_full(~B: Data, ~d: +List<B>, ~f: B -> Nat, +ids: +List<Nat>, cover: Covers(~B,~d,~f,ids),
  +b: B, +listed: E.Member(B,b,d)) -> E.Member(B,b,boards(~B,~d,~f,ids)):
  pack(~B,~d,~f,ids,b,listed,cover(b,listed))

def full(~B: Data, ~d: +List<B>, ~f: B -> Nat, +ids: +List<Nat>, cover: Covers(~B,~d,~f,ids),
  +k: +List<B>, within: Sub(~B,k,d)) -> Sub(~B,k,boards(~B,~d,~f,ids)):
  b => hit => unpack_full(~B,~d,~f,ids,cover,b,within(b,hit))

# Guarantees: the completed lower region is contained in every upper iterate.
# Why it matters: a positive lower certificate cannot conflict with an upper exclusion.
law viability_sandwich:
  for ~B: Data
  for ~d: +List<B>
  for ~f: B -> Nat
  for ~bag: Bag(~B)
  for ~mono: Monotone(~B,~bag)
  for ~ids: +List<Nat>
  for ~cover: Covers(~B,~d,~f,ids)
  for +n: Nat
  Sub(~B,result(~B,~d,~f,~bag,~Lower{},ids),region(~B,~d,~f,~bag,~Upper{},ids,n))
def viability_sandwich(B,d,f,bag,mono,ids,cover,n):
  match n:
    case 0n:
      full(~B,~d,~f,ids,cover,result(~B,~d,~f,~bag,~Lower{},ids),
        inside(~B,~d,~f,finish(~B,~d,~f,~bag,~Lower{},ids)))
    case 1n++j:
      +k = result(~B,~d,~f,~bag,~Lower{},ids)
      +x = iterate(~B,~d,~f,~bag,~Upper{},ids,j)
      +xs = boards(~B,~d,~f,x)
      b => hit => retain(~B,~d,~f,~bag,~Upper{},x,b,
        viability_sandwich(~B,~d,~f,~bag,~mono,~ids,~cover,j,b,hit),
        introduce(~B,~d,~f,~bag,~Upper{},xs,f(b),b,inside(~B,~d,~f,finish(~B,~d,~f,~bag,~Lower{},ids),b,hit),
          {==},mono(k,xs,viability_sandwich(~B,~d,~f,~bag,~mono,~ids,~cover,j),b,
            viability_lower_complete(~B,~d,~f,~bag,ids,b,hit))))

# Guarantees: with singleton classes the completed upper result lies in every lower iterate.
# Why it matters: the two results therefore equal the greatest concrete closed subset of the domain.
law viability_singleton_exact:
  for ~B: Data
  for ~d: +List<B>
  for ~f: B -> Nat
  for ~bag: Bag(~B)
  for ~mono: Monotone(~B,~bag)
  for ~single: Singleton(~B,~d,~f)
  for ~ids: +List<Nat>
  for ~cover: Covers(~B,~d,~f,ids)
  for +n: Nat
  Sub(~B,result(~B,~d,~f,~bag,~Upper{},ids),region(~B,~d,~f,~bag,~Lower{},ids,n))
def viability_singleton_exact(B,d,f,bag,mono,single,ids,cover,n):
  match n:
    case 0n:
      full(~B,~d,~f,ids,cover,result(~B,~d,~f,~bag,~Upper{},ids),
        inside(~B,~d,~f,finish(~B,~d,~f,~bag,~Upper{},ids)))
    case 1n++j:
      +k = result(~B,~d,~f,~bag,~Upper{},ids)
      +x = iterate(~B,~d,~f,~bag,~Lower{},ids,j)
      +xs = boards(~B,~d,~f,x)
      a => hit => retain(~B,~d,~f,~bag,~Lower{},x,a,
        viability_singleton_exact(~B,~d,~f,~bag,~mono,~single,~ids,~cover,j,a,hit),
        lower_intro(~B,~d,~f,~bag,xs,f(a),b => peer => same =>
          mono(k,xs,viability_singleton_exact(~B,~d,~f,~bag,~mono,~single,~ids,~cover,j),b,
            singleton_closed(~B,~d,~f,~bag,single,ids,b,
              viability_union(~B,~d,~f,finish(~B,~d,~f,~bag,~Upper{},ids),a,b,hit,peer,
                Equal.sym(Nat,f(b),f(a),same))))))

# A losing certificate only stores a natural rank for each board.
# Rank zero means even the first bag cannot be completed in the domain.
# Higher ranks may finish the bag, but cannot force a nondecreasing rank.
def at_least(~B: Data, ~rank: B -> Nat, +floor: Nat, +b: B) -> Bool:
  Nat.is_le(floor,rank(b))

def above(~B: Data, ~d: +List<B>, ~rank: B -> Nat, floor: Nat) -> +List<B>:
  select(~Nat,~B,~at_least(~B,~rank),floor,d)

def Drops(~B: Data, ~d: +List<B>, ~bag: Bag(~B), ~rank: B -> Nat) -> Type:
  @+b: B -> E.Member(B,b,d) -> {bag(above(~B,~d,~rank,rank(b)),b) == False{} : Bool}

def excludes(~B: Data, ~d: +List<B>, ~bag: Bag(~B), ~mono: Monotone(~B,~bag),
  ~rank: B -> Nat, ~drops: Drops(~B,~d,~bag,~rank),
  ~k: +List<B>, ~closed: Closed(~B,~bag,k), ~within: Sub(~B,k,d),
  +b: B, +hit: E.Member(B,b,k), lower: @+x: B -> E.Member(B,x,k) -> Le(rank(b),rank(x))) -> Empty:
  +target = above(~B,~d,~rank,rank(b))
  A.false_true(Equal.trans(Bool,False{},bag(target,b),True{},
    Equal.sym(Bool,bag(target,b),False{},drops(b,within(b,hit))),
    mono(k,target,x => yes => keep(~Nat,~B,~at_least(~B,~rank),rank(b),d,x,within(x,yes),lower(x,yes)),
      b,closed(b,hit))))

def greater(+a: Nat,+b: Nat,split: A.RowCut(a,b),no: Le(b,a) -> Empty) -> Le(1n+a,b):
  match split:
    case Inl{gt}: A.lt_succ_le(a,b,gt)
    case Inr{le}: Empty.absurd(Le(1n+a,b),no(le))

# Every member of a closed set would have to survive every rank cutoff.
def beyond(~B: Data, ~d: +List<B>, ~bag: Bag(~B), ~mono: Monotone(~B,~bag),
  ~rank: B -> Nat, ~drops: Drops(~B,~d,~bag,~rank),
  ~k: +List<B>, ~closed: Closed(~B,~bag,k), ~within: Sub(~B,k,d),
  +n: Nat, +b: B, hit: E.Member(B,b,k)) -> Le(n,rank(b)):
  match n:
    case 0n: A.zero_le(rank(b))
    case 1n++i:
      greater(i,rank(b),A.cut(i,rank(b)),le =>
        excludes(~B,~d,~bag,~mono,~rank,~drops,~k,~closed,~within,b,hit,
          x => yes => A.le_trans(rank(b),i,rank(x),le,
            beyond(~B,~d,~bag,~mono,~rank,~drops,~k,~closed,~within,i,x,yes))))

# Guarantees: one local rank test per board rules out every nonempty
# closed subset of the domain, regardless of how ranks were found.
law viability_rank_excludes:
  for ~B: Data
  for ~d: +List<B>
  for ~bag: Bag(~B)
  for ~mono: Monotone(~B,~bag)
  for ~rank: B -> Nat
  for ~drops: Drops(~B,~d,~bag,~rank)
  for ~k: +List<B>
  for ~closed: Closed(~B,~bag,k)
  for ~within: Sub(~B,k,d)
  for +b: B
  for hit: E.Member(B,b,k)
  Empty
def viability_rank_excludes(B,d,bag,mono,rank,drops,k,closed,within,b,hit):
  excludes(~B,~d,~bag,~mono,~rank,~drops,~k,~closed,~within,b,hit,
    beyond(~B,~d,~bag,~mono,~rank,~drops,~k,~closed,~within,rank(b)))
