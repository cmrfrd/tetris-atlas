import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as State
import ../Tetris/Policy.bend as P
import ../Tetris/Equality.bend as E
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/BoundaryStates.bend as B
import ./ViabilityClasses.bend as V
import ./Arithmetic.bend as A
import ./Policy.bend as Logic
import ./BoardSet.bend as Sets
import ./BoundaryFamily.bend as Family
import ./FamilyEntry.bend as Entry
import ./ReturnBranches.bend as Branches

# 18. Tetris as a controlled process

# F.wins takes a static predicate. Class iteration changes its target at
# every round. Thread the list through the same goal tree, using exactly
# the original expansion, candidate order, node validity and boundary test.
def landing(+xs: +List<G.Board>, s: G.State) -> Bool:
  G.State{+b,+mask} = s
  Bool.and(P.node_valid(G.State{b,mask}),Bool.and(U32.is_zero(mask),F.listed(xs,b)))

def run(+xs: +List<G.Board>, +depth: Nat, goal: F.Goal) -> Bool:
  match depth goal:
    case _ F.Known{bit}: bit
    case 0n F.Node{s}: landing(xs,s)
    case 1n+n F.Node{+s}: F.both(P.node_valid(s),u => run(xs,n,F.expand(~F.every_move,s)))
    case +n F.All{a,b}: F.both(run(xs,n,a),u => run(xs,n,b))
    case +n F.Any{a,b}: F.either(run(xs,n,a),u => run(xs,n,b))

def bag(+xs: +List<G.Board>, +b: G.Board) -> Bool:
  run(xs,7n,F.Node{G.State{b,0}})

def unstate(+xs: +List<G.Board>, +b: G.Board, hit: P.Member(G.State{b,0},B.boundary_states(xs))) ->
  E.Member(G.Board,b,xs):
  match xs:
    case Nil{}: hit
    case Con{+h,+rest}:
      match hit:
        case Inl{same}: Inl{Equal.cong(G.State,G.Board,State.state_board,G.State{b,0},G.State{h,0},same)}
        case Inr{later}: Inr{unstate(rest,b,later)}

def listed_mono(+xs: +List<G.Board>, +ys: +List<G.Board>, sub: V.Sub(~G.Board,xs,ys),
  +b: G.Board, yes: {F.listed(xs,b) == True{} : Bool}) -> {F.listed(ys,b) == True{} : Bool}:
  Logic.member_complete(B.boundary_states(ys),G.State{b,0},Sets.boundary_member(ys,b,
    sub(b,unstate(xs,b,Logic.member_sound(B.boundary_states(xs),G.State{b,0},yes)))))

# An affine inclusion can be used in either branch. For an All, if the
# new left branch fails then only that branch needs the inclusion. If
# it succeeds we have only the right branch left to prove.
def Lift(-T: Type, +x: Bool, +y: Bool) -> Type:
  T -> {x == True{} : Bool} -> {y == True{} : Bool}

def all_lift(-T: Type,+a: Bool,+b: Bool,+c: Bool,+d: Bool,left: Lift(T,a,c),right: Lift(T,b,d)) ->
  Lift(T,F.both(a,u => b),F.both(c,u => d)):
  match a c:
    case False{} value: sub => yes => Empty.absurd({F.both(value,u => d) == True{} : Bool},A.false_true(yes))
    case True{} False{}: sub => yes => left(sub,{==})
    case True{} True{}: right

def any_lift(-T: Type,+a: Bool,+b: Bool,+c: Bool,+d: Bool,left: Lift(T,a,c),right: Lift(T,b,d)) ->
  Lift(T,F.either(a,u => b),F.either(c,u => d)):
  match a c:
    case value True{}: sub => yes => {==}
    case True{} False{}: sub => yes => Empty.absurd({d == True{} : Bool},A.false_true(left(sub,{==})))
    case False{} False{}: right

def guard(-T: Type,+ok: Bool,+a: Bool,+b: Bool, more: Lift(T,a,b)) ->
  Lift(T,Bool.and(ok,a),Bool.and(ok,b)):
  match ok:
    case False{}: sub => yes => yes
    case True{}: more

def landing_mono(+xs: +List<G.Board>,+ys: +List<G.Board>,+s: G.State) ->
  Lift(V.Sub(~G.Board,xs,ys),landing(xs,s),landing(ys,s)):
  match s:
    case G.State{+b,+mask}:
      guard(V.Sub(~G.Board,xs,ys),P.node_valid(G.State{b,mask}),
        Bool.and(U32.is_zero(mask),F.listed(xs,b)),Bool.and(U32.is_zero(mask),F.listed(ys,b)),
        guard(V.Sub(~G.Board,xs,ys),U32.is_zero(mask),F.listed(xs,b),F.listed(ys,b),
          sub => yes => listed_mono(xs,ys,sub,b,yes)))

def run_mono(+xs: +List<G.Board>,+ys: +List<G.Board>,+depth: Nat,+goal: F.Goal) ->
  Lift(V.Sub(~G.Board,xs,ys),run(xs,depth,goal),run(ys,depth,goal)):
  match depth goal:
    case 0n F.Known{bit}: sub => yes => yes
    case 1n+n F.Known{bit}: sub => yes => yes
    case 0n F.Node{+s}: landing_mono(xs,ys,s)
    case 1n++n F.Node{+s}:
      +tree = F.expand(~F.every_move,s)
      all_lift(V.Sub(~G.Board,xs,ys),P.node_valid(s),run(xs,n,tree),P.node_valid(s),run(ys,n,tree),
        sub => yes => yes,run_mono(xs,ys,n,tree))
    case 0n F.All{+a,+b}:
      all_lift(V.Sub(~G.Board,xs,ys),run(xs,0n,a),run(xs,0n,b),run(ys,0n,a),run(ys,0n,b),
        run_mono(xs,ys,0n,a),run_mono(xs,ys,0n,b))
    case 1n++n F.All{+a,+b}:
      all_lift(V.Sub(~G.Board,xs,ys),run(xs,1n+n,a),run(xs,1n+n,b),run(ys,1n+n,a),run(ys,1n+n,b),
        run_mono(xs,ys,1n+n,a),run_mono(xs,ys,1n+n,b))
    case 0n F.Any{+a,+b}:
      any_lift(V.Sub(~G.Board,xs,ys),run(xs,0n,a),run(xs,0n,b),run(ys,0n,a),run(ys,0n,b),
        run_mono(xs,ys,0n,a),run_mono(xs,ys,0n,b))
    case 1n++n F.Any{+a,+b}:
      any_lift(V.Sub(~G.Board,xs,ys),run(xs,1n+n,a),run(xs,1n+n,b),run(ys,1n+n,a),run(ys,1n+n,b),
        run_mono(xs,ys,1n+n,a),run_mono(xs,ys,1n+n,b))

# Keep the proof as a named function with explicit arguments. Specializing
# a template with a lambda calling run_mono at depth seven would normalize
# the game tree during export.
def preserve(+xs: +List<G.Board>,+ys: +List<G.Board>,sub: V.Sub(~G.Board,xs,ys),
  +b: G.Board,yes: {bag(xs,b) == True{} : Bool}) -> {bag(ys,b) == True{} : Bool}:
  run_mono(xs,ys,7n,F.Node{G.State{b,0}},sub,yes)

# Guarantees: enlarging the refill target preserves every winning seven-draw decision.
# Why it matters: the concrete game supplies the monotone operator required for class bounds.
law viability_game_monotone:
  V.Monotone(~G.Board,~bag)
def viability_game_monotone():
  preserve

# At a fixed target the list fold and the existing online evaluator agree
# on every goal, including nested choices before the next draw.
def fixed(~xs: +List<G.Board>, depth: Nat, goal: F.Goal) -> Bool:
  F.evaluate(~F.every_move,~(b => F.listed(xs,b)),depth,goal)

def combine(~op: Bool -> (Unit -> Bool) -> Bool, +a: Bool,+b: Bool,+c: Bool,+d: Bool,
  left: {a == c : Bool},right: {b == d : Bool}) ->
  {op(a,u => b) == op(c,u => d) : Bool}:
  %left : {op(a,u => b) == op(_,u => d) : Bool}
  Equal.cong(Bool,Bool,x => op(a,u => x),b,d,right)

def landing_exact(~xs: +List<G.Board>, +s: G.State) ->
  {landing(xs,s) == F.landing(~(b => F.listed(xs,b)),s) : Bool}:
  match s:
    case G.State{b,mask}: {==}

def agrees(~xs: +List<G.Board>, +depth: Nat, +goal: F.Goal) ->
  {run(xs,depth,goal) == fixed(~xs,depth,goal) : Bool}:
  match depth goal:
    case 0n F.Known{bit}: {==}
    case 1n+n F.Known{bit}: {==}
    case 0n F.Node{+s}: landing_exact(~xs,s)
    case 1n++n F.Node{+s}:
      +tree = F.expand(~F.every_move,s)
      Equal.cong(Bool,Bool,x => F.both(P.node_valid(s),u => x),run(xs,n,tree),fixed(~xs,n,tree),agrees(~xs,n,tree))
    case 0n F.All{+a,+b}:
      combine(~F.both,run(xs,0n,a),run(xs,0n,b),fixed(~xs,0n,a),fixed(~xs,0n,b),
        agrees(~xs,0n,a),agrees(~xs,0n,b))
    case 1n++n F.All{+a,+b}:
      combine(~F.both,run(xs,1n+n,a),run(xs,1n+n,b),fixed(~xs,1n+n,a),fixed(~xs,1n+n,b),
        agrees(~xs,1n+n,a),agrees(~xs,1n+n,b))
    case 0n F.Any{+a,+b}:
      combine(~F.either,run(xs,0n,a),run(xs,0n,b),fixed(~xs,0n,a),fixed(~xs,0n,b),
        agrees(~xs,0n,a),agrees(~xs,0n,b))
    case 1n++n F.Any{+a,+b}:
      combine(~F.either,run(xs,1n+n,a),run(xs,1n+n,b),fixed(~xs,1n+n,a),fixed(~xs,1n+n,b),
        agrees(~xs,1n+n,a),agrees(~xs,1n+n,b))

# Guarantees: a seven-turn class query is exactly the standard all-moves one-bag game.
# Why it matters: the original return-tree extractor can consume the class decision unchanged.
law viability_game_exact:
  for ~xs: +List<G.Board>
  for +b: G.Board
  {bag(xs,b) == F.wins(~F.every_move,~(a => F.listed(xs,a)),7n,G.State{b,0}) : Bool}
def viability_game_exact(xs,b):
  agrees(~xs,7n,F.Node{G.State{b,0}})

# Convert pointwise closure into the Boolean expected by the existing
# boundary-bank extractor. The only landing predicate is exact membership.
def wins(~xs: +List<G.Board>, b: G.Board) -> Bool:
  F.wins(~F.every_move,~(a => F.listed(xs,a)),7n,G.State{b,0})

def closed(~xs: +List<G.Board>, todo: +List<G.Board>) -> Bool:
  F.closed(~F.every_move,~(a => F.listed(xs,a)),todo)

def both_from(-T: Type,+a: Bool,+b: Bool,left: T -> {a == True{} : Bool},right: T -> {b == True{} : Bool},
  proof: T) -> {Bool.and(a,b) == True{} : Bool}:
  match a:
    case False{}: left(proof)
    case True{}: right(proof)

def pointwise(~xs: +List<G.Board>, +todo: +List<G.Board>,
  all: @+b: G.Board -> E.Member(G.Board,b,todo) -> {bag(xs,b) == True{} : Bool}) ->
  {closed(~xs,todo) == True{} : Bool}:
  match todo:
    case Nil{}: {==}
    case Con{+h,+rest}:
      both_from(@+b: G.Board -> E.Member(G.Board,b,Con{h,rest}) -> {bag(xs,b) == True{} : Bool},
        wins(~xs,h),closed(~xs,rest),
        each => Equal.trans(Bool,wins(~xs,h),bag(xs,h),True{},
          Equal.sym(Bool,bag(xs,h),wins(~xs,h),viability_game_exact(~xs,h)),each(h,Inl{{==}})),
        each => pointwise(~xs,rest,b => hit => each(b,Inr{hit})),all)

# Guarantees: a list closed under the concrete bag test and containing empty yields infinite play.
# Why it matters: the existing extractor supplies actual responses to every legal draw.
law viability_game_closed:
  for ~xs: +List<G.Board>
  for step: V.Closed(~G.Board,~bag,xs)
  for start: E.Member(G.Board,G.empty(),xs)
  Branches.InfinitePlay()
def viability_game_closed(xs,step,start):
  +checked = pointwise(~xs,xs,step)
  Family.boundary_bank_plays_forever(~xs,checked,
    Entry.entry_from_boundary(~F.every_move,~(a => F.listed(xs,a)),
      Entry.closed_member_wins(~F.every_move,~(a => F.listed(xs,a)),xs,G.empty(),checked,start)))

def lower(~d: +List<G.Board>, ~f: G.Board -> Nat, +ids: +List<Nat>) -> +List<G.Board>:
  V.result(~G.Board,~d,~f,~bag,~V.Lower{},ids)

# Guarantees: over a covered domain no upper round can exclude a completed lower member.
# Why it matters: the finite comparison now uses the actual game with all rotations and columns.
law viability_game_bounds:
  for ~d: +List<G.Board>
  for ~f: G.Board -> Nat
  for ~ids: +List<Nat>
  for ~cover: V.Covers(~G.Board,~d,~f,ids)
  for +n: Nat
  V.Sub(~G.Board,lower(~d,~f,ids),V.region(~G.Board,~d,~f,~bag,~V.Upper{},ids,n))
def viability_game_bounds(d,f,ids,cover,n):
  V.viability_sandwich(~G.Board,~d,~f,~bag,~viability_game_monotone(),~ids,~cover,n)

# Guarantees: if the completed lower calculation retains empty, the actual new game has an infinite policy.
# Why it matters: no coverage or reachability premise is needed for this positive certificate.
law viability_game_survival:
  for ~d: +List<G.Board>
  for ~f: G.Board -> Nat
  for ~ids: +List<Nat>
  for start: E.Member(G.Board,G.empty(),lower(~d,~f,ids))
  Branches.InfinitePlay()
def viability_game_survival(d,f,ids,start):
  viability_game_closed(~lower(~d,~f,ids),V.viability_lower_complete(~G.Board,~d,~f,~bag,ids),start)
