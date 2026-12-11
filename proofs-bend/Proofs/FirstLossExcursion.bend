# 18. First losses before a positive-time return
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ./FirstLossSafety.bend as Safety
import ./FirstLossWords.bend as W
import ./FirstLossBank.bend as Bank
import ./ReturnBranches.bend as Root
import ./Arithmetic.bend as A

# Stop only after a successful placement reaches the target. Testing the
# starting state here would make any target certify itself in zero moves.
def stopped(~hit: G.State -> Bool, out: Maybe<&2,G.Outcome>, next: G.State -> Bool) -> Bool:
  match out:
    case None{}: True{}
    case Some{G.Invalid{}}: False{}
    case Some{G.TopOut{}}: False{}
    case Some{G.Played{+y,lines}}: Bool.or(hit(y),next(y))

def excursion(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool,
  +ctx: D, word: +List<G.Piece>, +x: G.State) -> Bool:
  match word:
    case Nil{}: True{}
    case Con{p,ps}: stopped(~hit,V.step(~D,~choose,ctx,G.draw(x,p)),y => excursion(~D,~choose,~hit,ctx,ps,y))

# A counterexample to renewal names one target and one suffix that loses
# before it can return. Neither a bound on return time nor a list of
# possible targets appears in the certificate.
def BadReturn(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D) -> Type:
  Exists(G.State,y => {hit(y) == True{} : Bool} & Exists(+List<G.Piece>,ps =>
    {excursion(~D,~choose,~hit,ctx,ps,y) == False{} : Bool}))

def Split(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D,+word: +List<G.Piece>,+x: G.State) -> Type:
  Or({excursion(~D,~choose,~hit,ctx,word,x) == False{} : Bool},BadReturn(~D,~choose,~hit,ctx))

# A failed stopped continuation implies the placement missed the target
# and its remaining suffix failed. Share these Boolean projections with
# the cutoff proof.
def missed(+a: Bool,+b: Bool,bad: {Bool.or(a,b) == False{} : Bool}) -> {a == False{} : Bool}:
  match a:
    case False{}: {==}
    case True{}: bad

def continued_loss(+a: Bool,+b: Bool,bad: {Bool.or(a,b) == False{} : Bool}) -> {b == False{} : Bool}:
  match a:
    case False{}: bad
    case True{}: Empty.absurd({b == False{} : Bool},A.false_true(Equal.sym(Bool,True{},False{},bad)))

def split_played(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D,+ps: +List<G.Piece>,
  +y: G.State,+flag: Bool, seen: {hit(y) == flag : Bool},
  child: Split(~D,~choose,~hit,ctx,ps,y)) ->
  Or({Bool.or(flag,excursion(~D,~choose,~hit,ctx,ps,y)) == False{} : Bool},BadReturn(~D,~choose,~hit,ctx)):
  match flag child:
    case _ Inr{later}: Inr{later}
    case True{} Inl{here}: Inr{(y,seen,ps,here)}
    case False{} Inl{here}: Inl{here}

def split_step(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D,+ps: +List<G.Piece>,
  +out: Maybe<&2,G.Outcome>, lose: {P.resume(V.run(~D,~choose,ctx,ps),out) == False{} : Bool},
  later: @+y: G.State -> {V.run(~D,~choose,ctx,ps)(y) == False{} : Bool} -> Split(~D,~choose,~hit,ctx,ps,y)) ->
  Or({stopped(~hit,out,y => excursion(~D,~choose,~hit,ctx,ps,y)) == False{} : Bool},BadReturn(~D,~choose,~hit,ctx)):
  match out:
    case None{}: Inl{lose}
    case Some{G.Invalid{}}: Inl{{==}}
    case Some{G.TopOut{}}: Inl{{==}}
    case Some{G.Played{+y,lines}}: split_played(~D,~choose,~hit,ctx,ps,y,hit(y),{==},later(y,lose))

# Guarantees: every failure decomposes into a loss before the first target,
# or a concrete target with a losing suffix before its next target.
law first_loss_excursion_counterexample:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~hit: G.State -> Bool
  for +ctx: D
  for +word: +List<G.Piece>
  for +x: G.State
  for bad: {V.run(~D,~choose,ctx,word)(x) == False{} : Bool}
  Split(~D,~choose,~hit,ctx,word,x)
def first_loss_excursion_counterexample(D,choose,hit,ctx,word,x,bad):
  match word:
    case Nil{}: Inl{bad}
    case Con{+p,+ps}: split_step(~D,~choose,~hit,ctx,ps,V.step(~D,~choose,ctx,G.draw(x,p)),bad,
      +y => fail => first_loss_excursion_counterexample(~D,~choose,~hit,ctx,ps,y,fail))

def false_if_true(+bit: Bool, yes: {bit == True{} : Bool}, no: {bit == False{} : Bool}) -> Empty:
  A.false_true(Equal.trans(Bool,False{},bit,True{},Equal.sym(Bool,bit,False{},no),yes))

def no_bad_return(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D,
  failed: BadReturn(~D,~choose,~hit,ctx),
  safe: @+y: G.State -> {hit(y) == True{} : Bool} -> @+ps: +List<G.Piece> -> {excursion(~D,~choose,~hit,ctx,ps,y) == True{} : Bool}) -> Empty:
  (+y,found,+word,no) = failed
  false_if_true(excursion(~D,~choose,~hit,ctx,word,y),safe(y,found,word),no)

def reject_split(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D,+word: +List<G.Piece>,+x: G.State,
  loss: Split(~D,~choose,~hit,ctx,word,x), opening: {excursion(~D,~choose,~hit,ctx,word,x) == True{} : Bool},
  safe: @+y: G.State -> {hit(y) == True{} : Bool} -> @+ps: +List<G.Piece> -> {excursion(~D,~choose,~hit,ctx,ps,y) == True{} : Bool}) -> Empty:
  match loss:
    case Inl{no}: false_if_true(excursion(~D,~choose,~hit,ctx,word,x),opening,no)
    case Inr{bad}: no_bad_return(~D,~choose,~hit,ctx,bad,safe)

def reject(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D,+x: G.State,
  failed: Safety.Counterexample(~D,~choose,ctx,x),
  initial: @+word: +List<G.Piece> -> {excursion(~D,~choose,~hit,ctx,word,x) == True{} : Bool},
  safe: @+y: G.State -> {hit(y) == True{} : Bool} -> @+ps: +List<G.Piece> -> {excursion(~D,~choose,~hit,ctx,ps,y) == True{} : Bool}) -> Empty:
  (+word,no) = failed
  reject_split(~D,~choose,~hit,ctx,word,x,first_loss_excursion_counterexample(~D,~choose,~hit,ctx,word,x,no),initial(word),safe)

# Guarantees: only two local excursion obligations suffice for any index.
# The second one applies to every target state and every legal suffix once.
law first_loss_excursion_certificate:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~hit: G.State -> Bool
  for +ctx: D
  for +x: G.State
  for +i: Nat
  for initial: @+word: +List<G.Piece> -> {excursion(~D,~choose,~hit,ctx,word,x) == True{} : Bool}
  for safe: @+y: G.State -> {hit(y) == True{} : Bool} -> @+ps: +List<G.Piece> -> {excursion(~D,~choose,~hit,ctx,ps,y) == True{} : Bool}
  {W.mass(~D,~choose,ctx,i,G.pieces(),x) == 0n : Nat}
def first_loss_excursion_certificate(D,choose,hit,ctx,x,i,initial,safe):
  Safety.forced_zero(W.mass(~D,~choose,ctx,i,G.pieces(),x),positive =>
    reject(~D,~choose,~hit,ctx,x,Safety.witness(~D,~choose,ctx,i,G.pieces(),x,positive),initial,safe))

# Guarantees: excursion safety from the new game and each target gives
# infinite play under this one online policy, even on streams without a return.
law first_loss_excursion_infinite_play:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~hit: G.State -> Bool
  for +ctx: D
  for initial: @+word: +List<G.Piece> -> {excursion(~D,~choose,~hit,ctx,word,G.init()) == True{} : Bool}
  for safe: @+y: G.State -> {hit(y) == True{} : Bool} -> @+ps: +List<G.Piece> -> {excursion(~D,~choose,~hit,ctx,ps,y) == True{} : Bool}
  Root.InfinitePlay()
def first_loss_excursion_infinite_play(D,choose,hit,ctx,initial,safe):
  Bank.first_loss_bank_from_zero(~D,~choose,ctx,+i =>
    first_loss_excursion_certificate(~D,~choose,~hit,ctx,G.init(),i,initial,safe))

# At a single restart state, a losing excursion always starts at the same
# board and bag. Extract that one word before consulting the safety proof.
def FailedExcursion(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D,+start: G.State) -> Type:
  Exists(+List<G.Piece>,ps => {excursion(~D,~choose,~hit,ctx,ps,start) == False{} : Bool})

def at_start(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D,+start: G.State,
  +word: +List<G.Piece>, parts: Split(~D,~choose,~hit,ctx,word,start),
  same: @+y: G.State -> {hit(y) == True{} : Bool} -> {y == start : G.State}) -> FailedExcursion(~D,~choose,~hit,ctx,start):
  match parts:
    case Inl{bad}: (word,bad)
    case Inr{target}:
      (+y,hit_y,+ps,bad) = target
      (ps,%same(y,hit_y) : {excursion(~D,~choose,~hit,ctx,ps,_) == False{} : Bool}
        bad)

def rejects_excursion(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D,+start: G.State,
  failed: FailedExcursion(~D,~choose,~hit,ctx,start),
  initial: @+word: +List<G.Piece> -> {excursion(~D,~choose,~hit,ctx,word,start) == True{} : Bool}) -> Empty:
  (+ps,bad) = failed
  false_if_true(excursion(~D,~choose,~hit,ctx,ps,start),initial(ps),bad)

def survives(+bit: Bool, rejects: {bit == False{} : Bool} -> Empty) -> {bit == True{} : Bool}:
  match bit:
    case False{}: Empty.absurd({False{} == True{} : Bool},rejects({==}))
    case True{}: {==}

# Guarantees: if every successful hit restores the starting board and bag,
# safety of the first excursion alone implies safety on all finite words.
law first_loss_single_return_safe:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~hit: G.State -> Bool
  for +ctx: D
  for +start: G.State
  for same: @+y: G.State -> {hit(y) == True{} : Bool} -> {y == start : G.State}
  for initial: @+word: +List<G.Piece> -> {excursion(~D,~choose,~hit,ctx,word,start) == True{} : Bool}
  Safety.safe(~D,~choose,ctx,start)
def first_loss_single_return_safe(D,choose,hit,ctx,start,same,initial):
  +word => survives(V.run(~D,~choose,ctx,word)(start),bad =>
    rejects_excursion(~D,~choose,~hit,ctx,start,at_start(~D,~choose,~hit,ctx,start,word,
      first_loss_excursion_counterexample(~D,~choose,~hit,ctx,word,start,bad),same),initial))

def or_right(+flag: Bool,+value: Bool, ok: {value == True{} : Bool}) -> {Bool.or(flag,value) == True{} : Bool}:
  match flag:
    case False{}: ok
    case True{}: {==}

def safe_step(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D,+ps: +List<G.Piece>,
  +out: Maybe<&2,G.Outcome>, safe: {P.resume(V.run(~D,~choose,ctx,ps),out) == True{} : Bool},
  child: @+y: G.State -> {V.run(~D,~choose,ctx,ps)(y) == True{} : Bool} -> {excursion(~D,~choose,~hit,ctx,ps,y) == True{} : Bool}) ->
  {stopped(~hit,out,y => excursion(~D,~choose,~hit,ctx,ps,y)) == True{} : Bool}:
  match out:
    case None{}: {==}
    case Some{G.Invalid{}}: safe
    case Some{G.TopOut{}}: safe
    case Some{G.Played{+y,lines}}: or_right(hit(y),excursion(~D,~choose,~hit,ctx,ps,y),child(y,safe))

# Guarantees: surviving a word implies surviving it up to its first live
# target visit. Together with single_return_safe this gives both directions.
law first_loss_safe_excursion:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~hit: G.State -> Bool
  for +ctx: D
  for +word: +List<G.Piece>
  for +x: G.State
  for safe: {V.run(~D,~choose,ctx,word)(x) == True{} : Bool}
  {excursion(~D,~choose,~hit,ctx,word,x) == True{} : Bool}
def first_loss_safe_excursion(D,choose,hit,ctx,word,x,safe):
  match word:
    case Nil{}: {==}
    case Con{+p,+ps}: safe_step(~D,~choose,~hit,ctx,ps,V.step(~D,~choose,ctx,G.draw(x,p)),safe,
      +y => ok => first_loss_safe_excursion(~D,~choose,~hit,ctx,ps,y,ok))
