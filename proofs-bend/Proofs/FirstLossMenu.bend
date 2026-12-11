import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ./FirstLossHandoff.bend as Logic

# 1. Excluding a class of online policies with a single finite word
#
# The first move is always offered. The second is optional and may depend
# on the whole visible turn. A rejected draw is vacuously safe, as in V.run.
def other(next: G.State -> Bool,+turn: G.Turn,move: Maybe<&2,P.AtlasMove>) -> Bool:
  match move:
    case None{}: False{}
    case Some{a}: P.resume(next,Some{P.play_move(turn,a)})

def reply(~first: G.Turn -> P.AtlasMove,~second: G.Turn -> Maybe<&2,P.AtlasMove>,
  next: G.State -> Bool,altNext: G.State -> Bool,draw: Maybe<&2,G.Turn>) -> Bool:
  match draw:
    case None{}: True{}
    case Some{+turn}: Bool.or(P.resume(next,Some{P.play_move(turn,first(turn))}),other(altNext,turn,second(turn)))

def survives(~first: G.Turn -> P.AtlasMove,~second: G.Turn -> Maybe<&2,P.AtlasMove>,word: +List<G.Piece>) -> G.State -> Bool:
  match word:
    case Nil{}: x => True{}
    case Con{p,+ps}: x => reply(~first,~second,survives(~first,~second,ps),survives(~first,~second,ps),G.draw(x,p))

def Matches(+turn: G.Turn,+answer: G.Outcome,move: Maybe<&2,P.AtlasMove>) -> Data:
  match move:
    case None{}: Empty
    case Some{a}: {answer == P.play_move(turn,a) : G.Outcome}

def Covers(~first: G.Turn -> P.AtlasMove,~second: G.Turn -> Maybe<&2,P.AtlasMove>,~choose: G.Turn -> P.AtlasMove) -> Type:
  @+t: G.Turn -> Either<&2,&2,{P.play_move(t,choose(t)) == P.play_move(t,first(t)) : G.Outcome},Matches(t,P.play_move(t,choose(t)),second(t))>

def resume_no(~first: G.Turn -> P.AtlasMove,~second: G.Turn -> Maybe<&2,P.AtlasMove>,
  ~choose: G.Turn -> P.AtlasMove,+ps: +List<G.Piece>,+out: G.Outcome,
  ih: @+y: G.State -> {survives(~first,~second,ps)(y) == False{} : Bool} -> {V.run(~Unit,~(ctx => choose),Unit{},ps)(y) == False{} : Bool},
  bad: {P.resume(survives(~first,~second,ps),Some{out}) == False{} : Bool}) -> {P.resume(V.run(~Unit,~(ctx => choose),Unit{},ps),Some{out}) == False{} : Bool}:
  match out:
    case G.Invalid{}: {==}
    case G.TopOut{}: {==}
    case G.Played{+y,k}: ih(y,bad)

def other_no(~first: G.Turn -> P.AtlasMove,~second: G.Turn -> Maybe<&2,P.AtlasMove>,+ps: +List<G.Piece>,+t: G.Turn,+out: G.Outcome,+alt: Maybe<&2,P.AtlasMove>,
  same: Matches(t,out,alt),bad: {other(survives(~first,~second,ps),t,alt) == False{} : Bool}) -> {P.resume(survives(~first,~second,ps),Some{out}) == False{} : Bool}:
  match alt:
    case None{}: Empty.absurd({P.resume(survives(~first,~second,ps),Some{out}) == False{} : Bool},same)
    case Some{a}:
      %Equal.sym(G.Outcome,out,P.play_move(t,a),same) : {P.resume(survives(~first,~second,ps),Some{_}) == False{} : Bool}
      bad

def choose_no(~first: G.Turn -> P.AtlasMove,~second: G.Turn -> Maybe<&2,P.AtlasMove>,
  ~choose: G.Turn -> P.AtlasMove,+ps: +List<G.Piece>,+t: G.Turn,
  which: Either<&2,&2,{P.play_move(t,choose(t)) == P.play_move(t,first(t)) : G.Outcome},Matches(t,P.play_move(t,choose(t)),second(t))>,
  bad: {reply(~first,~second,survives(~first,~second,ps),survives(~first,~second,ps),Some{t}) == False{} : Bool}) -> {P.resume(survives(~first,~second,ps),Some{P.play_move(t,choose(t))}) == False{} : Bool}:
  match which:
    case Inl{same}:
      %Equal.sym(G.Outcome,P.play_move(t,choose(t)),P.play_move(t,first(t)),same) : {P.resume(survives(~first,~second,ps),Some{_}) == False{} : Bool}
      Logic.bad_or_left(P.resume(survives(~first,~second,ps),Some{P.play_move(t,first(t))}),other(survives(~first,~second,ps),t,second(t)),bad)
    case Inr{same}:
      other_no(~first,~second,ps,t,P.play_move(t,choose(t)),second(t),same,
        Logic.bad_or_right(P.resume(survives(~first,~second,ps),Some{P.play_move(t,first(t))}),other(survives(~first,~second,ps),t,second(t)),bad))

def draw_no(~first: G.Turn -> P.AtlasMove,~second: G.Turn -> Maybe<&2,P.AtlasMove>,
  ~choose: G.Turn -> P.AtlasMove,+ps: +List<G.Piece>,+draw: Maybe<&2,G.Turn>,
  cover: Covers(~first,~second,~choose),
  ih: @+y: G.State -> {survives(~first,~second,ps)(y) == False{} : Bool} -> {V.run(~Unit,~(ctx => choose),Unit{},ps)(y) == False{} : Bool},
  bad: {reply(~first,~second,survives(~first,~second,ps),survives(~first,~second,ps),draw) == False{} : Bool}) ->
  {P.resume(V.run(~Unit,~(ctx => choose),Unit{},ps),V.step(~Unit,~(ctx => choose),Unit{},draw)) == False{} : Bool}:
  match draw:
    case None{}: bad
    case Some{+t}: resume_no(~first,~second,~choose,ps,P.play_move(t,choose(t)),ih,choose_no(~first,~second,~choose,ps,t,cover(t),bad))

# Guarantees: if even a separate choice at every node cannot survive the
# same finite word, every covered visible-turn policy fails on that word.
law first_loss_menu_excludes:
  for ~first: G.Turn -> P.AtlasMove
  for ~second: G.Turn -> Maybe<&2,P.AtlasMove>
  for ~choose: G.Turn -> P.AtlasMove
  for ~covers: Covers(~first,~second,~choose)
  for +word: +List<G.Piece>
  for +x: G.State
  for bad: {survives(~first,~second,word)(x) == False{} : Bool}
  {V.run(~Unit,~(ctx => choose),Unit{},word)(x) == False{} : Bool}
def first_loss_menu_excludes(first,second,choose,covers,word,x,bad):
  match word:
    case Nil{}: bad
    case Con{+p,+ps}:
      draw_no(~first,~second,~choose,ps,G.draw(x,p),covers,
        +y => fail => first_loss_menu_excludes(~first,~second,~choose,~covers,ps,y,fail),bad)

def pick(+base: P.AtlasMove,alt: Maybe<&2,P.AtlasMove>,flag: Bool) -> P.AtlasMove:
  match alt flag:
    case Some{a} True{}: a
    case _ _: base

def choice(~first: G.Turn -> P.AtlasMove,~second: G.Turn -> Maybe<&2,P.AtlasMove>,~flag: G.Turn -> Bool,t: G.Turn) -> P.AtlasMove:
  G.Turn{+b,+m,+p} = t
  pick(first(G.Turn{b,m,p}),second(G.Turn{b,m,p}),flag(G.Turn{b,m,p}))

def offered(+t: G.Turn,+base: P.AtlasMove,+alt: Maybe<&2,P.AtlasMove>,+flag: Bool) ->
  Either<&2,&2,{P.play_move(t,pick(base,alt,flag)) == P.play_move(t,base) : G.Outcome},
    Matches(t,P.play_move(t,pick(base,alt,flag)),alt)>:
  match alt flag:
    case None{} _: Inl{{==}}
    case Some{a} False{}: Inl{{==}}
    case Some{a} True{}: Inr{{==}}

def choice_offered(~first: G.Turn -> P.AtlasMove,~second: G.Turn -> Maybe<&2,P.AtlasMove>,~flag: G.Turn -> Bool,+t: G.Turn) ->
  Either<&2,&2,{P.play_move(t,choice(~first,~second,~flag,t)) == P.play_move(t,first(t)) : G.Outcome},
    Matches(t,P.play_move(t,choice(~first,~second,~flag,t)),second(t))>:
  match t:
    case G.Turn{+b,+m,+p}:
      offered(G.Turn{b,m,p},first(G.Turn{b,m,p}),second(G.Turn{b,m,p}),flag(G.Turn{b,m,p}))

# A Boolean selector can inspect every field of the visible turn.
law first_loss_selector_excluded:
  for ~first: G.Turn -> P.AtlasMove
  for ~second: G.Turn -> Maybe<&2,P.AtlasMove>
  for ~flag: G.Turn -> Bool
  for +word: +List<G.Piece>
  for +x: G.State
  for bad: {survives(~first,~second,word)(x) == False{} : Bool}
  {V.run(~Unit,~(ctx => choice(~first,~second,~flag)),Unit{},word)(x) == False{} : Bool}
def first_loss_selector_excluded(first,second,flag,word,x,bad):
  first_loss_menu_excludes(~first,~second,~choice(~first,~second,~flag),
    ~choice_offered(~first,~second,~flag),word,x,bad)
