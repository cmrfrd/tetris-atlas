import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Process.bend as T
import ../Tetris/Predecessor.bend as C
import ../Tetris/Value.bend as V
import ../Tetris/Equality.bend as E
import ./Equality.bend as BoolEq
import ./Arithmetic.bend as A
import ./Bag.bend as Bag
import ./FirstLossWords.bend as W
import ./FirstLossCutoff.bend as Cut
import ./FirstLossBank.bend as Bank
import ./FirstLossSafety.bend as Safety
import ./ReturnBranches.bend as Root

# The finite-horizon game already chooses a reply *after* observing each
# draw. Extract a deterministic candidate from that same choice expression.
def good(+d: Nat, +t: G.Turn, a: P.AtlasMove) -> Bool:
  T.evaluate(d,T.outcome_choice(P.play_move(t,a)))

def first(+d: Nat, +t: G.Turn, moves: +List<P.AtlasMove>) -> P.AtlasMove:
  match moves:
    case Nil{}: P.AtlasMove{G.R0{},10n}
    case Con{+a,rest}: P.choose_if(a,u => first(d,t,rest),good(d,t,a))

def choose(d: Nat, t: G.Turn) -> P.AtlasMove:
  first(d,t,C.candidates())

def known(+n: Nat, b: Bool) -> {T.evaluate(n,T.Known{b}) == b : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: {==}

def either(+n: Nat,+a: T.Choice,+b: T.Choice) ->
  {T.evaluate(n,T.Any{a,b}) == Bool.or(T.evaluate(n,a),T.evaluate(n,b)) : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: {==}

def both(+n: Nat,+a: T.Choice,+b: T.Choice) ->
  {T.evaluate(n,T.All{a,b}) == Bool.and(T.evaluate(n,a),T.evaluate(n,b)) : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: {==}

def pick(+d: Nat,+t: G.Turn,+a: P.AtlasMove,+rest: +List<P.AtlasMove>, +flag: Bool,
  same: {good(d,t,a) == flag : Bool}, hit: {Bool.or(flag,T.evaluate(d,T.reply_choices(rest,t))) == True{} : Bool},
  ih: {T.evaluate(d,T.reply_choices(rest,t)) == True{} : Bool} -> {good(d,t,first(d,t,rest)) == True{} : Bool}) ->
  {good(d,t,P.choose_if(a,u => first(d,t,rest),flag)) == True{} : Bool}:
  match flag:
    case True{}: same
    case False{}: ih(hit)

def first_good(+d: Nat,+t: G.Turn,+moves: +List<P.AtlasMove>,
  win: {T.evaluate(d,T.reply_choices(moves,t)) == True{} : Bool}) ->
  {good(d,t,first(d,t,moves)) == True{} : Bool}:
  match moves:
    case Nil{}:
      Empty.absurd({good(d,t,first(d,t,[])) == True{} : Bool},A.false_true(Equal.trans(Bool,False{},T.evaluate(d,T.Known{False{}}),True{},
        Equal.sym(Bool,T.evaluate(d,T.Known{False{}}),False{},known(d,False{})),win)))
    case Con{+a,+rest}:
      +child = T.outcome_choice(P.play_move(t,a))
      +tail = T.reply_choices(rest,t)
      pick(d,t,a,rest,good(d,t,a),{==},Equal.trans(Bool,Bool.or(good(d,t,a),T.evaluate(d,tail)),T.evaluate(d,T.Any{child,tail}),True{},
        Equal.sym(Bool,T.evaluate(d,T.Any{child,tail}),Bool.or(good(d,t,a),T.evaluate(d,tail)),either(d,child,tail)),win),
        yes => first_good(d,t,rest,yes))

def Revealed(+d: Nat, draw: Maybe<&2,G.Turn>) -> Data:
  match draw:
    case None{}: Unit
    case Some{+t}: {T.evaluate(d,T.reply_choices(C.candidates(),t)) == True{} : Bool}

def head(+d: Nat,+draw: Maybe<&2,G.Turn>,+tail: T.Choice, yes: {T.evaluate(d,T.draw_choice(draw,tail)) == True{} : Bool}) ->
  Revealed(d,draw):
  match draw:
    case None{}: Unit{}
    case Some{+t}:
      +a = T.reply_choices(C.candidates(),t)
      BoolEq.and_left(T.evaluate(d,a),T.evaluate(d,tail),Equal.trans(Bool,Bool.and(T.evaluate(d,a),T.evaluate(d,tail)),
        T.evaluate(d,T.All{a,tail}),True{},Equal.sym(Bool,T.evaluate(d,T.All{a,tail}),Bool.and(T.evaluate(d,a),T.evaluate(d,tail)),both(d,a,tail)),yes))

def tail_win(+d: Nat,+draw: Maybe<&2,G.Turn>,+tail: T.Choice, yes: {T.evaluate(d,T.draw_choice(draw,tail)) == True{} : Bool}) ->
  {T.evaluate(d,tail) == True{} : Bool}:
  match draw:
    case None{}: yes
    case Some{+t}:
      +a = T.reply_choices(C.candidates(),t)
      BoolEq.and_right(T.evaluate(d,a),T.evaluate(d,tail),Equal.trans(Bool,Bool.and(T.evaluate(d,a),T.evaluate(d,tail)),
        T.evaluate(d,T.All{a,tail}),True{},Equal.sym(Bool,T.evaluate(d,T.All{a,tail}),Bool.and(T.evaluate(d,a),T.evaluate(d,tail)),both(d,a,tail)),yes))

def at_draw(+d: Nat,+pieces: +List<G.Piece>,+x: G.State,+p: G.Piece, listed: E.Member(G.Piece,p,pieces),
  yes: {T.evaluate(d,T.draw_choices(pieces,x)) == True{} : Bool}) -> Revealed(d,G.draw(x,p)):
  match pieces:
    case Nil{}: Empty.absurd(Revealed(d,G.draw(x,p)),listed)
    case Con{+q,+qs}:
      match listed:
        case Inl{same}:
          %Equal.sym(G.Piece,p,q,same) : Revealed(d,G.draw(x,_))
          head(d,G.draw(x,q),T.draw_choices(qs,x),yes)
        case Inr{later}: at_draw(d,qs,x,p,later,tail_win(d,G.draw(x,q),T.draw_choices(qs,x),yes))

def Ready(+d: Nat, out: Maybe<&2,G.Outcome>) -> Data:
  match out:
    case None{}: Unit
    case Some{G.Invalid{}}: Empty
    case Some{G.TopOut{}}: Empty
    case Some{G.Played{y,lines}}: {T.survives(d,y) == True{} : Bool}

def outcome(+d: Nat,+out: G.Outcome, good: {T.evaluate(d,T.outcome_choice(out)) == True{} : Bool}) -> Ready(d,Some{out}):
  match out:
    case G.Invalid{}: A.false_true(Equal.trans(Bool,False{},T.evaluate(d,T.Known{False{}}),True{},Equal.sym(Bool,T.evaluate(d,T.Known{False{}}),False{},known(d,False{})),good))
    case G.TopOut{}: A.false_true(Equal.trans(Bool,False{},T.evaluate(d,T.Known{False{}}),True{},Equal.sym(Bool,T.evaluate(d,T.Known{False{}}),False{},known(d,False{})),good))
    case G.Played{y,lines}: good

def after_draw(+d: Nat,+draw: Maybe<&2,G.Turn>, yes: Revealed(d,draw)) -> Ready(d,V.step(~Nat,~choose,d,draw)):
  match draw:
    case None{}: Unit{}
    case Some{+t}: outcome(d,P.play_move(t,choose(d,t)),first_good(d,t,C.candidates(),yes))

# Guarantees: if the actual one-more-horizon game is winning, the fixed
# visible-turn selector finds a move landing in the d-horizon winning set.
law first_loss_viability_step:
  for +d: Nat
  for +x: G.State
  for +p: G.Piece
  for win: {T.survives(1n+d,x) == True{} : Bool}
  Ready(d,V.step(~Nat,~choose,d,G.draw(x,p)))
def first_loss_viability_step(d,x,p,win):
  after_draw(d,G.draw(x,p),at_draw(d,G.pieces(),x,p,Bag.piece_member(p),
    BoolEq.and_right(P.node_valid(x),T.evaluate(d,T.draw_choices(G.pieces(),x)),win)))

# A failed word for the selector yields a state with a precise optimal
# horizon gap, reachable along successful draws of this very policy.
def Gap(+d: Nat,+start: G.State) -> Data:
  Sigma<&2,&2,+List<G.Piece>,rev => Sigma<&2,&2,G.State,x =>
    Sigma<&2,&2,Cut.Path(~Nat,~choose,d,start,rev,x),_ =>
    Sigma<&2,&2,{T.survives(d,x) == True{} : Bool},_ => {T.survives(1n+d,x) == False{} : Bool}>>>>

def descend(+d: Nat,+start: G.State,+ps: +List<G.Piece>,+out: Maybe<&2,G.Outcome>, yes: Ready(d,out),
  bad: {P.resume(V.run(~Nat,~choose,d,ps),out) == False{} : Bool},
  ih: @+y: G.State -> @+lines: Nat -> {out == Some{G.Played{y,lines}} : Maybe<&2,G.Outcome>} ->
    {T.survives(d,y) == True{} : Bool} -> {V.run(~Nat,~choose,d,ps)(y) == False{} : Bool} -> Gap(d,start)) -> Gap(d,start):
  match out:
    case None{}: Empty.absurd(Gap(d,start),A.false_true(Equal.sym(Bool,True{},False{},bad)))
    case Some{G.Invalid{}}: Empty.absurd(Gap(d,start),yes)
    case Some{G.TopOut{}}: Empty.absurd(Gap(d,start),yes)
    case Some{G.Played{+y,+lines}}: ih(y,lines,{==},yes,bad)

def inspect(+d: Nat,+start: G.State,+rev: +List<G.Piece>,+x: G.State,
  +path: Cut.Path(~Nat,~choose,d,start,rev,x), +live: {T.survives(d,x) == True{} : Bool},
  +flag: Bool, +check: {T.survives(1n+d,x) == flag : Bool},
  next: {T.survives(1n+d,x) == True{} : Bool} -> Gap(d,start)) -> Gap(d,start):
  match flag:
    case False{}: (rev,x,path,live,check)
    case True{}: next(check)

# Guarantees: even when the optimal finite-horizon game may choose
# different strategies at different horizons, the single extracted policy
# can fail only after reaching a d-winning state that fails at d+1.
law first_loss_viability_gap:
  for +d: Nat
  for +start: G.State
  for +word: +List<G.Piece>
  for +rev: +List<G.Piece>
  for +x: G.State
  for +path: Cut.Path(~Nat,~choose,d,start,rev,x)
  for +live: {T.survives(d,x) == True{} : Bool}
  for bad: {V.run(~Nat,~choose,d,word)(x) == False{} : Bool}
  Gap(d,start)
def first_loss_viability_gap(d,start,word,rev,x,path,live,bad):
  match word:
    case Nil{}: Empty.absurd(Gap(d,start),A.false_true(Equal.sym(Bool,True{},False{},bad)))
    case Con{+p,+ps}:
      inspect(d,start,rev,x,path,live,T.survives(1n+d,x),{==},win =>
        descend(d,start,ps,V.step(~Nat,~choose,d,G.draw(x,p)),first_loss_viability_step(d,x,p,win),bad,
          +y => +lines => step => pass => fail => first_loss_viability_gap(d,start,ps,Con{p,rev},y,
            Cut.advance_path(~Nat,~choose,d,start,rev,x,p,y,lines,path,step),pass,fail)))

def Stable(+d: Nat,+start: G.State) -> Type:
  @+rev: +List<G.Piece> -> @+x: G.State -> Cut.Path(~Nat,~choose,d,start,rev,x) ->
    {T.survives(d,x) == True{} : Bool} -> {T.survives(1n+d,x) == True{} : Bool}

def exclude(+d: Nat,+start: G.State,gap: Gap(d,start),stable: Stable(d,start)) -> Empty:
  (+rev,+x,path,live,fail) = gap
  A.false_true(Equal.trans(Bool,False{},T.survives(1n+d,x),True{},Equal.sym(Bool,T.survives(1n+d,x),False{},fail),stable(rev,x,path,live)))

def forbid(+d: Nat,+start: G.State,+initial: {T.survives(d,start) == True{} : Bool}, stable: Stable(d,start),
  witness: Safety.Counterexample(~Nat,~choose,d,start)) -> Empty:
  (+word,failed) = witness
  exclude(d,start,first_loss_viability_gap(d,start,word,[],start,{==},initial,failed),stable)

# Guarantees: a single finite optimal horizon plus one reachable-state
# stabilization law synthesizes the infinite-play witness from empty.
law first_loss_viability_infinite_play:
  for +d: Nat
  for +initial: {T.survives(d,G.init()) == True{} : Bool}
  for stable: Stable(d,G.init())
  Root.InfinitePlay()
def first_loss_viability_infinite_play(d,initial,stable):
  Bank.first_loss_bank_from_zero(~Nat,~choose,d,+n => Safety.forced_zero(W.mass(~Nat,~choose,d,n,G.pieces(),G.init()),
    pos => forbid(d,G.init(),initial,stable,Safety.witness(~Nat,~choose,d,n,G.pieces(),G.init(),pos))))
