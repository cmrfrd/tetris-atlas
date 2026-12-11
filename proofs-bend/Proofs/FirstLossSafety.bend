import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ./Arithmetic.bend as A
import ./FullClear.bend as Clear
import ./FirstLossWords.bend as W

# The natural sum of two disjoint branch counts vanishes only when both do.
def left_zero(+a: Nat, +b: Nat, zero: {Nat.add(a,b) == 0n : Nat}) -> {a == 0n : Nat}:
  match a:
    case 0n: {==}
    case 1n++k: Empty.absurd({1n+k == 0n : Nat},Clear.succ_zero(Nat.add(k,b),zero))

def right_zero(+a: Nat, +b: Nat, zero: {Nat.add(a,b) == 0n : Nat}) -> {b == 0n : Nat}:
  match a:
    case 0n: zero
    case 1n++k: Empty.absurd({b == 0n : Nat},Clear.succ_zero(Nat.add(k,b),zero))

def empty_slot(+tree: W.LossLanguage, +i: Nat, zero: {W.cardinal(tree) == 0n : Nat}) ->
  {W.cardinal(W.at(tree,i)) == 0n : Nat}:
  match tree i:
    case W.NoLossWord{} _: {==}
    case W.EndLossWord{} _: {==}
    case W.RevealLossWord{p,+c,+r} 0n: left_zero(W.cardinal(c),W.cardinal(r),zero)
    case W.RevealLossWord{p,+c,+r} 1n++k: empty_slot(r,k,right_zero(W.cardinal(c),W.cardinal(r),zero))

def node_zero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +k: Nat, +x: G.State,
  zero: {W.mass(~D,~choose,ctx,k,G.pieces(),x) == 0n : Nat}) ->
  {W.cardinal(W.language(~D,~choose,ctx,k,G.pieces(),x)) == 0n : Nat}:
  Equal.trans(Nat,W.cardinal(W.language(~D,~choose,ctx,k,G.pieces(),x)),W.mass(~D,~choose,ctx,k,G.pieces(),x),0n,
    W.first_loss_language_card(~D,~choose,ctx,k,G.pieces(),x),zero)

def zeros(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State) -> Type:
  @+k: Nat -> {W.mass(~D,~choose,ctx,k,G.pieces(),x) == 0n : Nat}

def safe(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State) -> Type:
  @+word: +List<G.Piece> -> {V.run(~D,~choose,ctx,word)(x) == True{} : Bool}

def last_zero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +p: G.Piece,
  zero: {W.mass(~D,~choose,ctx,0n,G.pieces(),x) == 0n : Nat}) ->
  {W.cardinal(W.onward(0n,y => W.NoLossWord{},V.step(~D,~choose,ctx,G.draw(x,p)))) == 0n : Nat}:
  %W.last_slot(~D,~choose,ctx,p,x) : {W.cardinal(_) == 0n : Nat}
  empty_slot(W.language(~D,~choose,ctx,0n,G.pieces(),x),W.index(p),node_zero(~D,~choose,ctx,0n,x,zero))

def next_zero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +k: Nat, +x: G.State, +p: G.Piece,
  zero: {W.mass(~D,~choose,ctx,1n+k,G.pieces(),x) == 0n : Nat}) ->
  {W.cardinal(W.onward(1n+k,y => W.language(~D,~choose,ctx,k,G.pieces(),y),V.step(~D,~choose,ctx,G.draw(x,p)))) == 0n : Nat}:
  %W.slot(~D,~choose,ctx,k,p,x) : {W.cardinal(_) == 0n : Nat}
  empty_slot(W.language(~D,~choose,ctx,1n+k,G.pieces(),x),W.index(p),node_zero(~D,~choose,ctx,1n+k,x,zero))

def branch_zero(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, n: Nat, +out: Maybe<&2,G.Outcome>) -> Data:
  match n:
    case 0n: {W.cardinal(W.onward(0n,y => W.NoLossWord{},out)) == 0n : Nat}
    case 1n++k: {W.cardinal(W.onward(1n+k,y => W.language(~D,~choose,ctx,k,G.pieces(),y),out)) == 0n : Nat}

def at_piece(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +k: Nat, +x: G.State, +p: G.Piece,
  zero: {W.mass(~D,~choose,ctx,k,G.pieces(),x) == 0n : Nat}) ->
  branch_zero(~D,~choose,ctx,k,V.step(~D,~choose,ctx,G.draw(x,p))):
  match k:
    case 0n: last_zero(~D,~choose,ctx,x,p,zero)
    case 1n++k: next_zero(~D,~choose,ctx,k,x,p,zero)

def advance(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +rest: +List<G.Piece>, +out: Maybe<&2,G.Outcome>,
  empty: @+n: Nat -> branch_zero(~D,~choose,ctx,n,out),
  descend: @+y: G.State -> zeros(~D,~choose,ctx,y) -> {V.run(~D,~choose,ctx,rest)(y) == True{} : Bool}) ->
  {P.resume(V.run(~D,~choose,ctx,rest),out) == True{} : Bool}:
  match out:
    case None{}: {==}
    case Some{G.Invalid{}}: Empty.absurd({False{} == True{} : Bool},Clear.succ_zero(0n,empty(0n)))
    case Some{G.TopOut{}}: Empty.absurd({False{} == True{} : Bool},Clear.succ_zero(0n,empty(0n)))
    case Some{G.Played{+y,lines}}:
      descend(y,+k => Equal.trans(Nat,W.mass(~D,~choose,ctx,k,G.pieces(),y),W.cardinal(W.language(~D,~choose,ctx,k,G.pieces(),y)),0n,
        Equal.sym(Nat,W.cardinal(W.language(~D,~choose,ctx,k,G.pieces(),y)),W.mass(~D,~choose,ctx,k,G.pieces(),y),
          W.first_loss_language_card(~D,~choose,ctx,k,G.pieces(),y)),empty(1n+k)))

# Guarantees: all coefficients zero implies that the actual online runner
# survives every legal input from this state. Unavailable reveals are vacuous.
law first_loss_kernel_survives:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +word: +List<G.Piece>
  for +x: G.State
  for zero: zeros(~D,~choose,ctx,x)
  {V.run(~D,~choose,ctx,word)(x) == True{} : Bool}
def first_loss_kernel_survives(D,choose,ctx,word,x,zero):
  match word:
    case Nil{}: {==}
    case Con{+p,+rest}:
      advance(~D,~choose,ctx,rest,V.step(~D,~choose,ctx,G.draw(x,p)),+n => at_piece(~D,~choose,ctx,n,x,p,zero(n)),y => empty => first_loss_kernel_survives(~D,~choose,ctx,rest,y,empty))

# Finite variant of the reverse implication. If a sum is positive, select
# one actual first-failing word. This proof searches along positive summands
# only; the other direction can use the resulting single word linearly.
def Counterexample(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State) -> Data:
  Sigma<&2,&2,+List<G.Piece>,word => {V.run(~D,~choose,ctx,word)(x) == False{} : Bool}>

def extend(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +p: G.Piece, +x: G.State, +y: G.State, +lines: Nat,
  eq: {V.step(~D,~choose,ctx,G.draw(x,p)) == Some{G.Played{y,lines}} : Maybe<&2,G.Outcome>},
  w: Counterexample(~D,~choose,ctx,y)) -> Counterexample(~D,~choose,ctx,x):
  (+word,failure) = w
  (Con{p,word},%Equal.sym(Maybe<&2,G.Outcome>,V.step(~D,~choose,ctx,G.draw(x,p)),Some{G.Played{y,lines}},eq) :
    {P.resume(V.run(~D,~choose,ctx,word),_) == False{} : Bool}
    failure)

def played_witness(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +p: G.Piece, +x: G.State, +out: Maybe<&2,G.Outcome>,
  eq: {V.step(~D,~choose,ctx,G.draw(x,p)) == out : Maybe<&2,G.Outcome>}, +failed: Nat, next: G.State -> Nat,
  positive: {Nat.is_eq(0n,W.branch(failed,next,out)) == False{} : Bool},
  child: @+y: G.State -> {Nat.is_eq(0n,next(y)) == False{} : Bool} -> Counterexample(~D,~choose,ctx,y)) ->
  Counterexample(~D,~choose,ctx,x):
  match out:
    case None{}: Empty.absurd(Counterexample(~D,~choose,ctx,x),A.false_true(Equal.sym(Bool,True{},False{},positive)))
    case Some{G.Invalid{}}:
      (Con{p,[]},%Equal.sym(Maybe<&2,G.Outcome>,V.step(~D,~choose,ctx,G.draw(x,p)),Some{G.Invalid{}},eq) :
        {P.resume(V.run(~D,~choose,ctx,[]),_) == False{} : Bool}
        {==})
    case Some{G.TopOut{}}:
      (Con{p,[]},%Equal.sym(Maybe<&2,G.Outcome>,V.step(~D,~choose,ctx,G.draw(x,p)),Some{G.TopOut{}},eq) :
        {P.resume(V.run(~D,~choose,ctx,[]),_) == False{} : Bool}
        {==})
    case Some{G.Played{+y,+lines}}:
      extend(~D,~choose,ctx,p,x,y,lines,eq,child(y,positive))

def positive_tail(+a: Nat, +b: Nat, zero: {Nat.is_eq(0n,a) == True{} : Bool}, nonzero: {Nat.is_eq(0n,Nat.add(a,b)) == False{} : Bool}) ->
  {Nat.is_eq(0n,b) == False{} : Bool}:
  match a:
    case 0n: nonzero
    case 1n+k: Empty.absurd({Nat.is_eq(0n,b) == False{} : Bool},A.false_true(zero))

def pick(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +a: Nat, +b: Nat, +z: Bool, observed: {Nat.is_eq(0n,a) == z : Bool},
  yes: {Nat.is_eq(0n,Nat.add(a,b)) == False{} : Bool},
  left: {Nat.is_eq(0n,a) == False{} : Bool} -> Counterexample(~D,~choose,ctx,x), right: {Nat.is_eq(0n,b) == False{} : Bool} -> Counterexample(~D,~choose,ctx,x)) -> Counterexample(~D,~choose,ctx,x):
  match z:
    case False{}: left(observed)
    case True{}: right(positive_tail(a,b,observed,yes))

def witness(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, n: Nat, pieces: +List<G.Piece>, +x: G.State,
  positive: {Nat.is_eq(0n,W.mass(~D,~choose,ctx,n,pieces,x)) == False{} : Bool}) -> Counterexample(~D,~choose,ctx,x):
  match n pieces:
    case _ Nil{}: Empty.absurd(Counterexample(~D,~choose,ctx,x),A.false_true(Equal.sym(Bool,True{},False{},positive)))
    case 0n Con{+p,+rest}:
      +out = V.step(~D,~choose,ctx,G.draw(x,p))
      +a = W.branch(1n,y => 0n,out)
      +b = W.mass(~D,~choose,ctx,0n,rest,x)
      pick(~D,~choose,ctx,x,a,b,Nat.is_eq(0n,a),{==},positive,
        obs => played_witness(~D,~choose,ctx,p,x,out,{==},1n,y => 0n,obs,
          y => impossible => Empty.absurd(Counterexample(~D,~choose,ctx,y),A.false_true(Equal.sym(Bool,True{},False{},impossible)))),
        obs => witness(~D,~choose,ctx,0n,rest,x,obs))
    case 1n++k Con{+p,+rest}:
      +out = V.step(~D,~choose,ctx,G.draw(x,p))
      +a = W.branch(0n,y => W.mass(~D,~choose,ctx,k,G.pieces(),y),out)
      +b = W.mass(~D,~choose,ctx,1n+k,rest,x)
      pick(~D,~choose,ctx,x,a,b,Nat.is_eq(0n,a),{==},positive,
        obs => played_witness(~D,~choose,ctx,p,x,out,{==},0n,y => W.mass(~D,~choose,ctx,k,G.pieces(),y),obs,
          y => pos => witness(~D,~choose,ctx,k,G.pieces(),y,pos)),
        obs => witness(~D,~choose,ctx,1n+k,rest,x,obs))

def contradiction(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State,
  all: safe(~D,~choose,ctx,x), w: Counterexample(~D,~choose,ctx,x)) -> Empty:
  (+word,bad) = w
  A.false_true(Equal.trans(Bool,False{},V.run(~D,~choose,ctx,word)(x),True{},
    Equal.sym(Bool,V.run(~D,~choose,ctx,word)(x),False{},bad),all(word)))

def forced_zero(+value: Nat, absurd: {Nat.is_eq(0n,value) == False{} : Bool} -> Empty) -> {value == 0n : Nat}:
  match value:
    case 0n: {==}
    case 1n++k: Empty.absurd({1n+k == 0n : Nat},absurd({==}))

# Guarantees: safety of every finite input to the actual runner forces each
# first-loss numerator to vanish. A positive numerator would yield a replay.
law first_loss_kernel_zero:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +n: Nat
  for +x: G.State
  for all: safe(~D,~choose,ctx,x)
  {W.mass(~D,~choose,ctx,n,G.pieces(),x) == 0n : Nat}
def first_loss_kernel_zero(D,choose,ctx,n,x,all):
  forced_zero(W.mass(~D,~choose,ctx,n,G.pieces(),x),
    pos => contradiction(~D,~choose,ctx,x,all,witness(~D,~choose,ctx,n,G.pieces(),x,pos)))

# A successful replay of a first failure supplies a nonzero numerator at
# exactly that horizon, without enumerating any other legal piece word.
def zero_rejects(word: +List<G.Piece>,+tree: W.LossLanguage,zero: {W.cardinal(tree) == 0n : Nat}) ->
  {W.accepts(word,tree) == False{} : Bool}:
  match word:
    case Nil{}:
      match tree:
        case W.NoLossWord{}: {==}
        case W.EndLossWord{}: Empty.absurd({True{} == False{} : Bool},Clear.succ_zero(0n,zero))
        case W.RevealLossWord{p,k,ks}: {==}
    case Con{+p,ps}: zero_rejects(ps,W.at(tree,W.index(p)),empty_slot(tree,W.index(p),zero))

def first_loss_word_nonzero(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,+ctx: D,+p: G.Piece,+ps: +List<G.Piece>,+x: G.State,
  failed: {W.first_fails(~D,~choose,ctx,Con{p,ps},x) == True{} : Bool},
  zero: {W.mass(~D,~choose,ctx,List.length(&2,G.Piece,ps),G.pieces(),x) == 0n : Nat}) -> Empty:
  +n = List.length(&2,G.Piece,ps)
  +tree = W.language(~D,~choose,ctx,n,G.pieces(),x)
  A.false_true(Equal.trans(Bool,False{},W.accepts(Con{p,ps},tree),True{},
    Equal.sym(Bool,W.accepts(Con{p,ps},tree),False{},zero_rejects(Con{p,ps},tree,node_zero(~D,~choose,ctx,n,x,zero))),
    Equal.trans(Bool,W.accepts(Con{p,ps},tree),W.first_fails(~D,~choose,ctx,Con{p,ps},x),True{},
      W.first_loss_word_membership(~D,~choose,ctx,ps,p,x),failed)))
