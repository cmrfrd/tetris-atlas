# 18. A finite window for the first-excursion series
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ./Arithmetic.bend as A
import ./FullClear.bend as Clear
import ./Bag.bend as Bag
import ./FirstLossWords.bend as W
import ./FirstLossSafety.bend as Safety
import ./FirstLossReachable.bend as Reach
import ./FirstLossCutoff.bend as Cut
import ./FirstLossExcursion.bend as X
import ./FirstLossEmptyExcursion.bend as Start
import ./FirstLossExcursionMass.bend as M
import ./FirstLossExcursionZeros.bend as Z
import ./ReturnBranches.bend as Root

# First-loss windows for a fixed online policy. Offset zero is the very
# next reveal. A candidate cutoff needs only the zero pattern.
def Zero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool, +ctx: D, +x: G.State, +i: Nat) -> Data:
  {Z.pre(~D,~choose,~hit,ctx,i,G.pieces(),x) == 0n : Nat}

def InitialZeros(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool, +ctx: D, +x: G.State, +d: Nat) -> Type:
  @+i: Nat -> {Nat.is_lt(i,d) == True{} : Bool} -> Zero(~D,~choose,~hit,ctx,x,i)

# A reversed input prefix records the visible draws in a successful path
# from start to x with no successful target visit. A hit removes the branch.
def arrived(~hit: G.State -> Bool, out: Maybe<&2,G.Outcome>) -> Maybe<&2,G.State>:
  match out:
    case Some{G.Played{+y,lines}}: Bool.pick(Maybe<&2,G.State>,hit(y),None{},Some{y})
    case _: None{}

def follow(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool, ctx: D, p: G.Piece, prev: Maybe<&2,G.State>) -> Maybe<&2,G.State>:
  match prev:
    case None{}: None{}
    case Some{+x}: arrived(~hit,V.step(~D,~choose,ctx,G.draw(x,p)))

def reached(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool, +ctx: D, start: G.State, rev: +List<G.Piece>) -> Maybe<&2,G.State>:
  match rev:
    case Nil{}: Some{start}
    case Con{p,rest}: follow(~D,~choose,~hit,ctx,p,reached(~D,~choose,~hit,ctx,start,rest))

def Path(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool, +ctx: D, +start: G.State, +rev: +List<G.Piece>, +x: G.State) -> Data:
  {reached(~D,~choose,~hit,ctx,start,rev) == Some{x} : Maybe<&2,G.State>}

def advance_path(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool, +ctx: D, +start: G.State, +rev: +List<G.Piece>,
  +x: G.State, +p: G.Piece, +y: G.State, +lines: Nat, live: Path(~D,~choose,~hit,ctx,start,rev,x),
  outside: {hit(y) == False{} : Bool},
  step: {V.step(~D,~choose,ctx,G.draw(x,p)) == Some{G.Played{y,lines}} : Maybe<&2,G.Outcome>}) ->
  Path(~D,~choose,~hit,ctx,start,Con{p,rev},y):
  %outside : {reached(~D,~choose,~hit,ctx,start,Con{p,rev}) == Bool.pick(Maybe<&2,G.State>,_,None{},Some{y}) : Maybe<&2,G.State>}
  Equal.trans(Maybe<&2,G.State>,reached(~D,~choose,~hit,ctx,start,Con{p,rev}),arrived(~hit,V.step(~D,~choose,ctx,G.draw(x,p))),Bool.pick(Maybe<&2,G.State>,hit(y),None{},Some{y}),
    Equal.cong(Maybe<&2,G.State>,Maybe<&2,G.State>,m => follow(~D,~choose,~hit,ctx,p,m),reached(~D,~choose,~hit,ctx,start,rev),Some{x},live),
    Equal.cong(Maybe<&2,G.Outcome>,Maybe<&2,G.State>,o => arrived(~hit,o),V.step(~D,~choose,ctx,G.draw(x,p)),Some{G.Played{y,lines}},step))

def Late(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool, +ctx: D, +d: Nat, +x: G.State) -> Data:
  {Nat.is_eq(0n,Z.pre(~D,~choose,~hit,ctx,d,G.pieces(),x)) == False{} : Bool}

# A concrete reachable state with d zero coefficients followed by a
# positive one. The witness reaches this state strictly before any hit.
def Gap(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool, +ctx: D, +start: G.State, +d: Nat) -> Type:
  Exists(+List<G.Piece>,rev => Exists(G.State,x => Path(~D,~choose,~hit,ctx,start,rev,x) &
    InitialZeros(~D,~choose,~hit,ctx,x,d) & Late(~D,~choose,~hit,ctx,d,x)))

def through(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool, +ctx: D, +x: G.State, +d: Nat,
  early: InitialZeros(~D,~choose,~hit,ctx,x,d), last: Zero(~D,~choose,~hit,ctx,x,d), +i: Nat,
  bound: {Nat.is_le(i,d) == True{} : Bool}, which: A.RowCut(i,d)) -> Zero(~D,~choose,~hit,ctx,x,i):
  match which:
    case Inl{before}: early(i,before)
    case Inr{after}:
      %Equal.sym(Nat,i,d,A.le_antisymm(i,d,bound,after)) : Zero(~D,~choose,~hit,ctx,x,_)
      last

# Any zero parent count forces the selected branch's nonnegative contribution
# to vanish. For a played child at offset i this reads the parent at i+1.
def child_gap(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool, +ctx: D, +start: G.State, +d: Nat, +rest: +List<G.Piece>,
  +out: Maybe<&2,G.Outcome>, +failed: {X.stopped(~hit,out,y => X.excursion(~D,~choose,~hit,ctx,rest,y)) == False{} : Bool},
  branches: @+n: Nat -> {Nat.is_le(n,d) == True{} : Bool} -> {Z.branch(~D,~choose,~hit,ctx,n,out) == 0n : Nat},
  ih: @+y: G.State -> @+lines: Nat -> {out == Some{G.Played{y,lines}} : Maybe<&2,G.Outcome>} -> {hit(y) == False{} : Bool} ->
    InitialZeros(~D,~choose,~hit,ctx,y,d) -> {X.excursion(~D,~choose,~hit,ctx,rest,y) == False{} : Bool} -> Gap(~D,~choose,~hit,ctx,start,d)) ->
  Gap(~D,~choose,~hit,ctx,start,d):
  match out:
    case None{}: Empty.absurd(Gap(~D,~choose,~hit,ctx,start,d),A.false_true(Equal.sym(Bool,True{},False{},failed)))
    case Some{G.Invalid{}}: Empty.absurd(Gap(~D,~choose,~hit,ctx,start,d),Clear.succ_zero(0n,branches(0n,A.zero_le(d))))
    case Some{G.TopOut{}}: Empty.absurd(Gap(~D,~choose,~hit,ctx,start,d),Clear.succ_zero(0n,branches(0n,A.zero_le(d))))
    case Some{G.Played{+y,+lines}}:
      +outside = X.missed(hit(y),X.excursion(~D,~choose,~hit,ctx,rest,y),failed)
      ih(y,lines,{==},outside,+i => before =>
        %outside : {M.onward(M.BeforeReturn{},_,W.mass(~D,~choose,ctx,i,G.pieces(),y),Z.pre(~D,~choose,~hit,ctx,i,G.pieces(),y)) == 0n : Nat}
        branches(1n+i,A.lt_succ_le(i,d,before)),
        X.continued_loss(hit(y),X.excursion(~D,~choose,~hit,ctx,rest,y),failed))

def inspect(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool, +ctx: D, +d: Nat, +start: G.State, +rev: +List<G.Piece>, +x: G.State,
  live: Path(~D,~choose,~hit,ctx,start,rev,x), early: InitialZeros(~D,~choose,~hit,ctx,x,d),
  which: Either<&2,&2,Zero(~D,~choose,~hit,ctx,x,d),Late(~D,~choose,~hit,ctx,d,x)>,
  descend: Zero(~D,~choose,~hit,ctx,x,d) -> InitialZeros(~D,~choose,~hit,ctx,x,d) -> Gap(~D,~choose,~hit,ctx,start,d)) -> Gap(~D,~choose,~hit,ctx,start,d):
  match which:
    case Inl{zero}: descend(zero,early)
    case Inr{positive}: (rev,x,live,early,positive)

# Guarantees: a losing excursion after a certified d-zero start exhibits
# a reachable failure of the local zero-extension implication. Width zero
# also works. Each descent follows the given input and consumes one draw.
law first_loss_excursion_cutoff_gap:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~hit: G.State -> Bool
  for +ctx: D
  for +start: G.State
  for +d: Nat
  for +word: +List<G.Piece>
  for +rev: +List<G.Piece>
  for +x: G.State
  for +live: Path(~D,~choose,~hit,ctx,start,rev,x)
  for early: InitialZeros(~D,~choose,~hit,ctx,x,d)
  for +failed: {X.excursion(~D,~choose,~hit,ctx,word,x) == False{} : Bool}
  Gap(~D,~choose,~hit,ctx,start,d)
def first_loss_excursion_cutoff_gap(D,choose,hit,ctx,start,d,word,rev,x,live,early,failed):
  match word:
    case Nil{}: Empty.absurd(Gap(~D,~choose,~hit,ctx,start,d),A.false_true(Equal.sym(Bool,True{},False{},failed)))
    case Con{+p,+rest}:
      inspect(~D,~choose,~hit,ctx,d,start,rev,x,live,early,Cut.decide(Z.pre(~D,~choose,~hit,ctx,d,G.pieces(),x)),+last => window =>
        child_gap(~D,~choose,~hit,ctx,start,d,rest,V.step(~D,~choose,ctx,G.draw(x,p)),failed,
          +i => bound => Z.select_zero(~D,~choose,~hit,ctx,i,p,G.pieces(),x,Bag.piece_member(p),through(~D,~choose,~hit,ctx,x,d,window,last,i,bound,A.cut(i,d))),
          +y => +lines => step => outside => onward => +bad => first_loss_excursion_cutoff_gap(~D,~choose,~hit,ctx,start,d,rest,Con{p,rev},y,
            advance_path(~D,~choose,~hit,ctx,start,rev,x,p,y,lines,live,outside,step),onward,bad)))

def Extends(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool, +ctx: D, +start: G.State, +d: Nat) -> Type:
  @+rev: +List<G.Piece> -> @+x: G.State -> Path(~D,~choose,~hit,ctx,start,rev,x) ->
    InitialZeros(~D,~choose,~hit,ctx,x,d) -> Zero(~D,~choose,~hit,ctx,x,d)

def exclude(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool, +ctx: D, +start: G.State, +d: Nat,
  gap: Gap(~D,~choose,~hit,ctx,start,d), extend: Extends(~D,~choose,~hit,ctx,start,d)) -> Empty:
  (+rev,+x,path,window,positive) = gap
  A.false_true(Equal.sym(Bool,True{},False{},Equal.trans(Bool,True{},Nat.is_eq(0n,Z.pre(~D,~choose,~hit,ctx,d,G.pieces(),x)),False{},
    Equal.sym(Bool,Nat.is_eq(0n,Z.pre(~D,~choose,~hit,ctx,d,G.pieces(),x)),True{},
      Equal.cong(Nat,Bool,v => Nat.is_eq(0n,v),Z.pre(~D,~choose,~hit,ctx,d,G.pieces(),x),0n,extend(rev,x,path,window))),positive)))

# Guarantees: a finite initial window and a one-step extension implication
# at states reached before the first hit certify the whole excursion.
law first_loss_excursion_cutoff_safe:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~hit: G.State -> Bool
  for +ctx: D
  for +start: G.State
  for +d: Nat
  for early: InitialZeros(~D,~choose,~hit,ctx,start,d)
  for extend: Extends(~D,~choose,~hit,ctx,start,d)
  @+word: +List<G.Piece> -> {X.excursion(~D,~choose,~hit,ctx,word,start) == True{} : Bool}
def first_loss_excursion_cutoff_safe(D,choose,hit,ctx,start,d,early,extend):
  +word => X.survives(X.excursion(~D,~choose,~hit,ctx,word,start),+bad =>
    exclude(~D,~choose,~hit,ctx,start,d,first_loss_excursion_cutoff_gap(~D,~choose,~hit,ctx,start,d,word,[],start,{==},early,bad),extend))

# Guarantees: the same finite-window certificate, stopped at empty refills,
# suffices from the actual new game. Post-return histories require no check.
law first_loss_empty_excursion_cutoff:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +d: Nat
  for early: InitialZeros(~D,~choose,~Start.hit,ctx,G.init(),d)
  for extend: Extends(~D,~choose,~Start.hit,ctx,G.init(),d)
  Root.InfinitePlay()
def first_loss_empty_excursion_cutoff(D,choose,ctx,d,early,extend):
  Start.first_loss_empty_excursion_play(~D,~choose,ctx,
    first_loss_excursion_cutoff_safe(~D,~choose,~Start.hit,ctx,G.init(),d,early,extend))

# A pre-return path also reaches the same endpoint in the full game.
# This lets safety of the policy discharge the extension test for any
# width, including on paths whose suffix will never return to the target.
def present(state: Maybe<&2,G.State>) -> Bool:
  match state:
    case None{}: False{}
    case Some{x}: True{}

def absent(+x: G.State, bad: {None{} == Some{x} : Maybe<&2,G.State>}) -> Empty:
  A.false_true(Equal.cong(Maybe<&2,G.State>,Bool,present,None{},Some{x},bad))

def project_hit(+y: G.State, +flag: Bool, +end: G.State,
  path: {Bool.pick(Maybe<&2,G.State>,flag,None{},Some{y}) == Some{end} : Maybe<&2,G.State>}) ->
  {Some{y} == Some{end} : Maybe<&2,G.State>}:
  match flag:
    case False{}: path
    case True{}: Empty.absurd({Some{y} == Some{end} : Maybe<&2,G.State>},absent(end,path))

def project_out(~hit: G.State -> Bool,+out: Maybe<&2,G.Outcome>, +end: G.State,
  path: {arrived(~hit,out) == Some{end} : Maybe<&2,G.State>}) ->
  {Cut.arrived(out) == Some{end} : Maybe<&2,G.State>}:
  match out:
    case None{}: path
    case Some{G.TopOut{}}: path
    case Some{G.Invalid{}}: path
    case Some{G.Played{+y,lines}}: project_hit(y,hit(y),end,path)

def project_follow(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D,
  +p: G.Piece,+end: G.State,+prev: Maybe<&2,G.State>,+full: Maybe<&2,G.State>,
  path: {follow(~D,~choose,~hit,ctx,p,prev) == Some{end} : Maybe<&2,G.State>},
  prefix: @+z: G.State -> {prev == Some{z} : Maybe<&2,G.State>} -> {full == Some{z} : Maybe<&2,G.State>}) ->
  {Cut.follow(~D,~choose,ctx,p,full) == Some{end} : Maybe<&2,G.State>}:
  match prev:
    case None{}: Empty.absurd({Cut.follow(~D,~choose,ctx,p,full) == Some{end} : Maybe<&2,G.State>},absent(end,path))
    case Some{+z}:
      %Equal.sym(Maybe<&2,G.State>,full,Some{z},prefix(z,{==})) : {Cut.follow(~D,~choose,ctx,p,_) == Some{end} : Maybe<&2,G.State>}
      project_out(~hit,V.step(~D,~choose,ctx,G.draw(z,p)),end,path)

def full_path(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D,+start: G.State,
  +rev: +List<G.Piece>,+x: G.State, before: Path(~D,~choose,~hit,ctx,start,rev,x)) -> Cut.Path(~D,~choose,ctx,start,rev,x):
  match rev:
    case Nil{}: before
    case Con{+p,+ps}: project_follow(~D,~choose,~hit,ctx,p,x,reached(~D,~choose,~hit,ctx,start,ps),Cut.reached(~D,~choose,ctx,start,ps),before,
      +y => path => full_path(~D,~choose,~hit,ctx,start,ps,y,path))

# Guarantees: every safe policy satisfies the pre-return extension test
# for every width. Reachability refers to this same policy from its start.
law first_loss_excursion_cutoff_necessary:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~hit: G.State -> Bool
  for +ctx: D
  for +start: G.State
  for +d: Nat
  for safe: Safety.safe(~D,~choose,ctx,start)
  Extends(~D,~choose,~hit,ctx,start,d)
def first_loss_excursion_cutoff_necessary(D,choose,hit,ctx,start,d,safe):
  +rev => +x => path => window => Z.first_loss_safe_pre_return_zero(~D,~choose,~hit,ctx,x,
    Reach.first_loss_reachable_safety(~D,~choose,ctx,start,rev,x,full_path(~D,~choose,~hit,ctx,start,rev,x,path),safe))(d)
