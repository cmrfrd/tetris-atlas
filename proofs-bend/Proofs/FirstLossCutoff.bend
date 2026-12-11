import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ./Arithmetic.bend as A
import ./FullClear.bend as Clear
import ./FirstLossWords.bend as W
import ./FirstLossSafety.bend as Safety
import ./FirstLossBank.bend as Bank
import ./ReturnBranches.bend as Root

# First-loss windows for a fixed online policy. Offset zero is the very
# next reveal. A candidate cutoff needs only the zero pattern.
def Zero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +i: Nat) -> Data:
  {W.mass(~D,~choose,ctx,i,G.pieces(),x) == 0n : Nat}

def InitialZeros(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +d: Nat) -> Type:
  @+i: Nat -> {Nat.is_lt(i,d) == True{} : Bool} -> Zero(~D,~choose,ctx,x,i)

# A reversed input prefix records the visible draws in a successful path
# from start to x. Extending that path costs one list constructor.
def arrived(out: Maybe<&2,G.Outcome>) -> Maybe<&2,G.State>:
  match out:
    case Some{G.Played{y,lines}}: Some{y}
    case _: None{}

def follow(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ctx: D, p: G.Piece, prev: Maybe<&2,G.State>) -> Maybe<&2,G.State>:
  match prev:
    case None{}: None{}
    case Some{+x}: arrived(V.step(~D,~choose,ctx,G.draw(x,p)))

def reached(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, start: G.State, rev: +List<G.Piece>) -> Maybe<&2,G.State>:
  match rev:
    case Nil{}: Some{start}
    case Con{p,rest}: follow(~D,~choose,ctx,p,reached(~D,~choose,ctx,start,rest))

def Path(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +start: G.State, +rev: +List<G.Piece>, +x: G.State) -> Data:
  {reached(~D,~choose,ctx,start,rev) == Some{x} : Maybe<&2,G.State>}

def advance_path(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +start: G.State, +rev: +List<G.Piece>,
  +x: G.State, +p: G.Piece, +y: G.State, +lines: Nat, live: Path(~D,~choose,ctx,start,rev,x),
  step: {V.step(~D,~choose,ctx,G.draw(x,p)) == Some{G.Played{y,lines}} : Maybe<&2,G.Outcome>}) ->
  Path(~D,~choose,ctx,start,Con{p,rev},y):
  Equal.trans(Maybe<&2,G.State>,reached(~D,~choose,ctx,start,Con{p,rev}),arrived(V.step(~D,~choose,ctx,G.draw(x,p))),Some{y},
    Equal.cong(Maybe<&2,G.State>,Maybe<&2,G.State>,m => follow(~D,~choose,ctx,p,m),reached(~D,~choose,ctx,start,rev),Some{x},live),
    Equal.cong(Maybe<&2,G.Outcome>,Maybe<&2,G.State>,arrived,V.step(~D,~choose,ctx,G.draw(x,p)),Some{G.Played{y,lines}},step))

def Late(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +d: Nat, +x: G.State) -> Data:
  {Nat.is_eq(0n,W.mass(~D,~choose,ctx,d,G.pieces(),x)) == False{} : Bool}

# A concrete reachable state with d zero coefficients followed by a
# positive one. The witness uses a prefix of the original failing play.
def Gap(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +start: G.State, +d: Nat) -> Type:
  Exists(+List<G.Piece>,rev => Exists(G.State,x => Path(~D,~choose,ctx,start,rev,x) &
    InitialZeros(~D,~choose,ctx,x,d) & Late(~D,~choose,ctx,d,x)))

def through(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +d: Nat,
  early: InitialZeros(~D,~choose,ctx,x,d), last: Zero(~D,~choose,ctx,x,d), +i: Nat,
  bound: {Nat.is_le(i,d) == True{} : Bool}, which: A.RowCut(i,d)) -> Zero(~D,~choose,ctx,x,i):
  match which:
    case Inl{before}: early(i,before)
    case Inr{after}:
      %Equal.sym(Nat,i,d,A.le_antisymm(i,d,bound,after)) : Zero(~D,~choose,ctx,x,_)
      last

# Any zero parent count forces the selected branch's nonnegative contribution
# to vanish. For a played child at offset i this reads the parent at i+1.
def child_gap(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +start: G.State, +d: Nat, +rest: +List<G.Piece>,
  +out: Maybe<&2,G.Outcome>, failed: {P.resume(V.run(~D,~choose,ctx,rest),out) == False{} : Bool},
  branches: @+n: Nat -> {Nat.is_le(n,d) == True{} : Bool} -> Safety.branch_zero(~D,~choose,ctx,n,out),
  ih: @+y: G.State -> @+lines: Nat -> {out == Some{G.Played{y,lines}} : Maybe<&2,G.Outcome>} ->
    InitialZeros(~D,~choose,ctx,y,d) -> {V.run(~D,~choose,ctx,rest)(y) == False{} : Bool} -> Gap(~D,~choose,ctx,start,d)) ->
  Gap(~D,~choose,ctx,start,d):
  match out:
    case None{}: Empty.absurd(Gap(~D,~choose,ctx,start,d),A.false_true(Equal.sym(Bool,True{},False{},failed)))
    case Some{G.Invalid{}}: Empty.absurd(Gap(~D,~choose,ctx,start,d),Clear.succ_zero(0n,branches(0n,A.zero_le(d))))
    case Some{G.TopOut{}}: Empty.absurd(Gap(~D,~choose,ctx,start,d),Clear.succ_zero(0n,branches(0n,A.zero_le(d))))
    case Some{G.Played{+y,+lines}}:
      ih(y,lines,{==},+i => before =>
        Equal.trans(Nat,W.mass(~D,~choose,ctx,i,G.pieces(),y),W.cardinal(W.language(~D,~choose,ctx,i,G.pieces(),y)),0n,
          Equal.sym(Nat,W.cardinal(W.language(~D,~choose,ctx,i,G.pieces(),y)),W.mass(~D,~choose,ctx,i,G.pieces(),y),
            W.first_loss_language_card(~D,~choose,ctx,i,G.pieces(),y)),branches(1n+i,A.lt_succ_le(i,d,before))),failed)

def decide(+n: Nat) -> Either<&2,&2,{n == 0n : Nat},{Nat.is_eq(0n,n) == False{} : Bool}>:
  match n:
    case 0n: Inl{{==}}
    case 1n+k: Inr{{==}}

def inspect(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +d: Nat, +start: G.State, +rev: +List<G.Piece>, +x: G.State,
  live: Path(~D,~choose,ctx,start,rev,x), early: InitialZeros(~D,~choose,ctx,x,d),
  which: Either<&2,&2,Zero(~D,~choose,ctx,x,d),Late(~D,~choose,ctx,d,x)>,
  descend: Zero(~D,~choose,ctx,x,d) -> InitialZeros(~D,~choose,ctx,x,d) -> Gap(~D,~choose,ctx,start,d)) -> Gap(~D,~choose,ctx,start,d):
  match which:
    case Inl{zero}: descend(zero,early)
    case Inr{positive}: (rev,x,live,early,positive)

# Guarantees: a losing finite play after a certified d-zero start exhibits
# a reachable failure of the local zero-extension implication. Width zero
# also works. Each descent follows the given input and consumes one draw.
law first_loss_cutoff_gap:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +start: G.State
  for +d: Nat
  for +word: +List<G.Piece>
  for +rev: +List<G.Piece>
  for +x: G.State
  for +live: Path(~D,~choose,ctx,start,rev,x)
  for early: InitialZeros(~D,~choose,ctx,x,d)
  for failed: {V.run(~D,~choose,ctx,word)(x) == False{} : Bool}
  Gap(~D,~choose,ctx,start,d)
def first_loss_cutoff_gap(D,choose,ctx,start,d,word,rev,x,live,early,failed):
  match word:
    case Nil{}: Empty.absurd(Gap(~D,~choose,ctx,start,d),A.false_true(Equal.sym(Bool,True{},False{},failed)))
    case Con{+p,+rest}:
      inspect(~D,~choose,ctx,d,start,rev,x,live,early,decide(W.mass(~D,~choose,ctx,d,G.pieces(),x)),+last => window =>
        child_gap(~D,~choose,ctx,start,d,rest,V.step(~D,~choose,ctx,G.draw(x,p)),failed,
          +i => bound => Safety.at_piece(~D,~choose,ctx,i,x,p,through(~D,~choose,ctx,x,d,window,last,i,bound,A.cut(i,d))),
          +y => +lines => step => onward => bad => first_loss_cutoff_gap(~D,~choose,ctx,start,d,rest,Con{p,rev},y,
            advance_path(~D,~choose,ctx,start,rev,x,p,y,lines,live,step),onward,bad)))

def Extends(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +start: G.State, +d: Nat) -> Type:
  @+rev: +List<G.Piece> -> @+x: G.State -> Path(~D,~choose,ctx,start,rev,x) ->
    InitialZeros(~D,~choose,ctx,x,d) -> Zero(~D,~choose,ctx,x,d)

def exclude(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +start: G.State, +d: Nat,
  gap: Gap(~D,~choose,ctx,start,d), extend: Extends(~D,~choose,ctx,start,d)) -> Empty:
  (+rev,+x,path,window,positive) = gap
  A.false_true(Equal.sym(Bool,True{},False{},Equal.trans(Bool,True{},Nat.is_eq(0n,W.mass(~D,~choose,ctx,d,G.pieces(),x)),False{},
    Equal.sym(Bool,Nat.is_eq(0n,W.mass(~D,~choose,ctx,d,G.pieces(),x)),True{},
      Equal.cong(Nat,Bool,v => Nat.is_eq(0n,v),W.mass(~D,~choose,ctx,d,G.pieces(),x),0n,extend(rev,x,path,window))),positive)))

def exclude_play(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +start: G.State, +d: Nat,
  early: InitialZeros(~D,~choose,ctx,start,d), extend: Extends(~D,~choose,ctx,start,d),
  bad: Safety.Counterexample(~D,~choose,ctx,start)) -> Empty:
  (+word,failed) = bad
  exclude(~D,~choose,ctx,start,d,first_loss_cutoff_gap(~D,~choose,ctx,start,d,word,[],start,{==},early,failed),extend)

# Guarantees: a single statewise implication on reachable states and d
# initial zeros produce the root infinite-play policy witness. A linear
# recurrence with nonzero leading term suffices for this implication.
law first_loss_cutoff_infinite_play:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +d: Nat
  for early: InitialZeros(~D,~choose,ctx,G.init(),d)
  for extend: Extends(~D,~choose,ctx,G.init(),d)
  Root.InfinitePlay()
def first_loss_cutoff_infinite_play(D,choose,ctx,d,early,extend):
  Bank.first_loss_bank_from_zero(~D,~choose,ctx,+n => Safety.forced_zero(W.mass(~D,~choose,ctx,n,G.pieces(),G.init()),
    pos => exclude_play(~D,~choose,ctx,G.init(),d,early,extend,Safety.witness(~D,~choose,ctx,n,G.pieces(),G.init(),pos))))
