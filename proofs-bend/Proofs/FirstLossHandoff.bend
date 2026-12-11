import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Process.bend as T
import ../Tetris/Predecessor.bend as C
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/Equality.bend as Keys
import ./Arithmetic.bend as A
import ./Equality.bend as Eq
import ./BoundaryFamily.bend as Family
import ./EveryMove.bend as Every
import ./FirstLossTable.bend as Table
import ./FirstLossViability.bend as V

# A successful online bag handoff may end on different boards for
# different reveals. If its composition with a finite winning horizon
# fails, one of its actual winning leaf conditions fails that horizon.
def and_bad(+a: Bool,+b: Bool, no: {Bool.and(a,b) == False{} : Bool}) ->
  Either<&2,&2,{a == False{} : Bool},{b == False{} : Bool}>:
  match a:
    case False{}: Inl{{==}}
    case True{}: Inr{no}

def no_both(+a: Bool,+b: Bool, yes: {a == True{} : Bool}, no: {Bool.and(a,b) == False{} : Bool}) -> {b == False{} : Bool}:
  %yes : {Bool.and(_,b) == False{} : Bool}
  no

def bad_or_left(+a: Bool,+b: Bool,no: {Bool.or(a,b) == False{} : Bool}) -> {a == False{} : Bool}:
  match a:
    case False{}: {==}
    case True{}: Empty.absurd({True{} == False{} : Bool},A.false_true(Equal.sym(Bool,True{},False{},no)))

def bad_or_right(+a: Bool,+b: Bool,no: {Bool.or(a,b) == False{} : Bool}) -> {b == False{} : Bool}:
  match a:
    case False{}: no
    case True{}: Empty.absurd({b == False{} : Bool},A.false_true(Equal.sym(Bool,True{},False{},no)))

def BadTurn(+n: Nat,+x: G.State) -> Data:
  Sigma<&2,&2,G.Piece,p => Sigma<&2,&2,G.Turn,t => Sigma<&2,&2,
    {G.draw(x,p) == Some{t} : Maybe<&2,G.Turn>},_ =>
    {T.evaluate(n,T.reply_choices(C.candidates(),t)) == False{} : Bool}>>>

def choose_side(+n: Nat,+x: G.State,+p: G.Piece,+t: G.Turn,+tail: T.Choice,
  drawn: {G.draw(x,p) == Some{t} : Maybe<&2,G.Turn>},
  which: Either<&2,&2,{T.evaluate(n,T.reply_choices(C.candidates(),t)) == False{} : Bool},{T.evaluate(n,tail) == False{} : Bool}>,
  later: {T.evaluate(n,tail) == False{} : Bool} -> BadTurn(n,x)) -> BadTurn(n,x):
  match which:
    case Inl{bad}: (p,t,drawn,bad)
    case Inr{bad}: later(bad)

def draw_case(+n: Nat,+x: G.State,+p: G.Piece,+tail: T.Choice,+draw: Maybe<&2,G.Turn>,
  actual: {G.draw(x,p) == draw : Maybe<&2,G.Turn>}, bad: {T.evaluate(n,T.draw_choice(draw,tail)) == False{} : Bool},
  later: {T.evaluate(n,tail) == False{} : Bool} -> BadTurn(n,x)) -> BadTurn(n,x):
  match draw:
    case None{}: later(bad)
    case Some{+t}:
      +replies = T.reply_choices(C.candidates(),t)
      choose_side(n,x,p,t,tail,actual,and_bad(T.evaluate(n,replies),T.evaluate(n,tail),
        Equal.trans(Bool,Bool.and(T.evaluate(n,replies),T.evaluate(n,tail)),T.evaluate(n,T.All{replies,tail}),False{},
          Equal.sym(Bool,T.evaluate(n,T.All{replies,tail}),Bool.and(T.evaluate(n,replies),T.evaluate(n,tail)),V.both(n,replies,tail)),bad)),later)

def find_draw(+n: Nat,+x: G.State,+ps: +List<G.Piece>, bad: {T.evaluate(n,T.draw_choices(ps,x)) == False{} : Bool}) -> BadTurn(n,x):
  match ps:
    case Nil{}: Empty.absurd(BadTurn(n,x),A.false_true(Equal.trans(Bool,False{},T.evaluate(n,T.Known{True{}}),True{},
      Equal.sym(Bool,T.evaluate(n,T.Known{True{}}),False{},bad),V.known(n,True{}))))
    case Con{+p,+rest}:
      draw_case(n,x,p,T.draw_choices(rest,x),G.draw(x,p),{==},bad,no => find_draw(n,x,rest,no))

def no_replies(+n: Nat,+t: G.Turn,+a: P.AtlasMove,+tail: +List<P.AtlasMove>,
  bad: {T.evaluate(n,T.reply_choices(Con{a,tail},t)) == False{} : Bool}) ->
  {Bool.or(V.good(n,t,a),T.evaluate(n,T.reply_choices(tail,t))) == False{} : Bool}:
  +first = T.outcome_choice(P.play_move(t,a))
  +rest = T.reply_choices(tail,t)
  Equal.trans(Bool,Bool.or(T.evaluate(n,first),T.evaluate(n,rest)),T.evaluate(n,T.Any{first,rest}),False{},
    Equal.sym(Bool,T.evaluate(n,T.Any{first,rest}),Bool.or(T.evaluate(n,first),T.evaluate(n,rest)),V.either(n,first,rest)),bad)

def failed_move(+n: Nat,+t: G.Turn,+moves: +List<P.AtlasMove>,+move: P.AtlasMove, listed: Keys.Member(P.AtlasMove,move,moves),
  bad: {T.evaluate(n,T.reply_choices(moves,t)) == False{} : Bool}) -> {V.good(n,t,move) == False{} : Bool}:
  match moves:
    case Nil{}: Empty.absurd({V.good(n,t,move) == False{} : Bool},listed)
    case Con{+a,+tail}:
      match listed:
        case Inl{same}:
          %Equal.sym(P.AtlasMove,move,a,same) : {V.good(n,t,_) == False{} : Bool}
          bad_or_left(V.good(n,t,a),T.evaluate(n,T.reply_choices(tail,t)),no_replies(n,t,a,tail,bad))
        case Inr{later}: failed_move(n,t,tail,move,later,bad_or_right(V.good(n,t,a),T.evaluate(n,T.reply_choices(tail,t)),no_replies(n,t,a,tail,bad)))

def Miss(~mem: G.Board -> Bool,+extra: Nat) -> Data:
  Sigma<&2,&2,G.State,y => Sigma<&2,&2,{F.landing(~mem,y) == True{} : Bool},_ => {T.survives(extra,y) == False{} : Bool}>>

def descend(~cands: G.Turn -> +List<P.AtlasMove>,~mem: G.Board -> Bool,+n: Nat,+extra: Nat,+t: G.Turn,
  hit: Family.Hit(~cands,~mem,n,t), bad: {T.evaluate(Nat.add(n,extra),T.reply_choices(C.candidates(),t)) == False{} : Bool},
  later: @+y: G.State -> Table.Wins(~cands,~mem,n,y) -> {T.survives(Nat.add(n,extra),y) == False{} : Bool} -> Miss(~mem,extra)) -> Miss(~mem,extra):
  (+move,+next,+lines,+played,win) = hit
  +k = Nat.add(n,extra)
  failed = failed_move(k,t,C.candidates(),move,Every.played_is_candidate(t,move,next,lines,played),bad)
  later(next,win,%played : {T.evaluate(k,T.outcome_choice(_)) == False{} : Bool}
    failed)

def answer(~cands: G.Turn -> +List<P.AtlasMove>,~mem: G.Board -> Bool,+n: Nat,+extra: Nat,+x: G.State,
  +win: Table.Wins(~cands,~mem,1n+n,x), chosen: BadTurn(Nat.add(n,extra),x),
  later: @+y: G.State -> Table.Wins(~cands,~mem,n,y) -> {T.survives(Nat.add(n,extra),y) == False{} : Bool} -> Miss(~mem,extra)) -> Miss(~mem,extra):
  (+p,+t,drawn,bad) = chosen
  accepted = Table.at_piece(~cands,~mem,n,x,p,Table.split(~cands,~mem,n,x,win))
  descend(~cands,~mem,n,extra,t,Family.pick(~cands,~mem,n,t,cands(t),
    %drawn : {F.evaluate(~cands,~mem,n,F.draw_goal(~cands,_)) == True{} : Bool}
    accepted),bad,later)

def find_leaf(~cands: G.Turn -> +List<P.AtlasMove>,~mem: G.Board -> Bool,+d: Nat,+extra: Nat,+x: G.State,
  +win: Table.Wins(~cands,~mem,d,x), bad: {T.survives(Nat.add(d,extra),x) == False{} : Bool}) -> Miss(~mem,extra):
  match d:
    case 0n: (x,win,bad)
    case 1n++n:
      +valid = Family.both_left(P.node_valid(x),u => F.evaluate(~cands,~mem,n,F.expand(~cands,x)),win)
      +k = Nat.add(n,extra)
      answer(~cands,~mem,n,extra,x,win,find_draw(k,x,G.pieces(),no_both(P.node_valid(x),T.evaluate(k,T.draw_choices(G.pieces(),x)),valid,bad)),
        +y => w => no => find_leaf(~cands,~mem,n,extra,y,w,no))

def cannot_miss(~mem: G.Board -> Bool,+extra: Nat,miss: Miss(~mem,extra),
  lands: @+y: G.State -> {F.landing(~mem,y) == True{} : Bool} -> {T.survives(extra,y) == True{} : Bool}) -> Empty:
  (+y,reached,failed) = miss
  A.false_true(Equal.trans(Bool,False{},T.survives(extra,y),True{},Equal.sym(Bool,T.survives(extra,y),False{},failed),lands(y,reached)))

def must_hold(+b: Bool, no: {b == False{} : Bool} -> Empty) -> {b == True{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: Empty.absurd({False{} == True{} : Bool},no({==}))

# Guarantees: winning a d-draw handoff to leaves that each survive extra
# draws certifies d+extra draws of the optimal online game, on the original
# board and bag. All forty candidate moves are considered after each reveal.
law first_loss_handoff_horizon:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~mem: G.Board -> Bool
  for +d: Nat
  for +extra: Nat
  for +x: G.State
  for +win: Table.Wins(~cands,~mem,d,x)
  for lands: @+y: G.State -> {F.landing(~mem,y) == True{} : Bool} -> {T.survives(extra,y) == True{} : Bool}
  {T.survives(Nat.add(d,extra),x) == True{} : Bool}
def first_loss_handoff_horizon(cands,mem,d,extra,x,win,lands):
  must_hold(T.survives(Nat.add(d,extra),x),no => cannot_miss(~mem,extra,find_leaf(~cands,~mem,d,extra,x,win,no),lands))
