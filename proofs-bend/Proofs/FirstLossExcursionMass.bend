# 18. First-loss counts on each side of a return
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ./FirstLossWords.bend as W
import ./Arithmetic.bend as A

type Part is Data:
  BeforeReturn{}
  AfterReturn{}

# A hit occurs only at the successor of a successful placement. Once it
# occurs, all subsequent first losses belong to AfterReturn. In particular
# a top-out never counts as a return, even on the last draw of a bag.
def immediate(part: Part) -> Nat:
  match part:
    case BeforeReturn{}: 1n
    case AfterReturn{}: 0n

def onward(part: Part, hit: Bool, full: Nat, no_hit: Nat) -> Nat:
  match part hit:
    case _ False{}: no_hit
    case BeforeReturn{} True{}: 0n
    case AfterReturn{} True{}: full

def count(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool,
  +ctx: D, +part: Part, +n: Nat, pieces: +List<G.Piece>, +x: G.State) -> Nat:
  match n pieces:
    case _ Nil{}: 0n
    case 0n Con{+p,rest}:
      Nat.add(W.branch(immediate(part),y => 0n,V.step(~D,~choose,ctx,G.draw(x,p))),
        count(~D,~choose,~hit,ctx,part,0n,rest,x))
    case 1n++k Con{+p,rest}:
      Nat.add(W.branch(0n,+y => onward(part,hit(y),W.mass(~D,~choose,ctx,k,G.pieces(),y),
        count(~D,~choose,~hit,ctx,part,k,G.pieces(),y)),V.step(~D,~choose,ctx,G.draw(x,p))),
        count(~D,~choose,~hit,ctx,part,1n+k,rest,x))

def partition(+full: Nat,+before: Nat,+after: Nat) -> Data:
  {full == Nat.add(before,after) : Nat}

def add_parts(+x: Nat,+a: Nat,+b: Nat,+y: Nat,+c: Nat,+d: Nat,
  left: partition(x,a,b), right: partition(y,c,d)) -> partition(Nat.add(x,y),Nat.add(a,c),Nat.add(b,d)):
  Equal.trans(Nat,Nat.add(x,y),Nat.add(Nat.add(a,b),Nat.add(c,d)),Nat.add(Nat.add(a,c),Nat.add(b,d)),
    A.add_equal(x,Nat.add(a,b),y,Nat.add(c,d),left,right),A.regroup(a,b,c,d))

def last(+out: Maybe<&2,G.Outcome>) ->
  partition(W.branch(1n,y => 0n,out),W.branch(1n,y => 0n,out),W.branch(0n,y => 0n,out)):
  match out:
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}
    case Some{G.Played{y,lines}}: {==}

def at_success(+flag: Bool,+full: Nat,+a: Nat,+b: Nat, child: partition(full,a,b)) ->
  partition(full,onward(BeforeReturn{},flag,full,a),onward(AfterReturn{},flag,full,b)):
  match flag:
    case True{}: {==}
    case False{}: child

# Continuation counts are evaluated on the full catalogue after each draw.
def remainder(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,
  +ctx: D,+part: Part,+k: Nat,+y: G.State) -> Nat:
  onward(part,hit(y),W.mass(~D,~choose,ctx,k,G.pieces(),y),count(~D,~choose,~hit,ctx,part,k,G.pieces(),y))

def at_draw(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ~hit: G.State -> Bool, +ctx: D, +k: Nat,
  +out: Maybe<&2,G.Outcome>, child: @+y: G.State -> partition(W.mass(~D,~choose,ctx,k,G.pieces(),y),
    count(~D,~choose,~hit,ctx,BeforeReturn{},k,G.pieces(),y),count(~D,~choose,~hit,ctx,AfterReturn{},k,G.pieces(),y))) ->
  partition(W.branch(0n,+y => W.mass(~D,~choose,ctx,k,G.pieces(),y),out),
    W.branch(0n,+y => remainder(~D,~choose,~hit,ctx,BeforeReturn{},k,y),out),
    W.branch(0n,+y => remainder(~D,~choose,~hit,ctx,AfterReturn{},k,y),out)):
  match out:
    case Some{G.Played{+y,lines}}: at_success(hit(y),W.mass(~D,~choose,ctx,k,G.pieces(),y),
      count(~D,~choose,~hit,ctx,BeforeReturn{},k,G.pieces(),y),count(~D,~choose,~hit,ctx,AfterReturn{},k,G.pieces(),y),child(y))
    case None{}: {==}
    case Some{G.TopOut{}}: {==}
    case Some{G.Invalid{}}: {==}

# Guarantees: at each draw the full first-loss numerator equals the sum of
# losses before a first target visit and losses after such a visit. Each
# returning branch resumes the same policy on its actual board and bag.
law first_loss_excursion_mass:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~hit: G.State -> Bool
  for +ctx: D
  for +n: Nat
  for +pieces: +List<G.Piece>
  for +x: G.State
  partition(W.mass(~D,~choose,ctx,n,pieces,x),count(~D,~choose,~hit,ctx,BeforeReturn{},n,pieces,x),
    count(~D,~choose,~hit,ctx,AfterReturn{},n,pieces,x))
def first_loss_excursion_mass(D,choose,hit,ctx,n,pieces,x):
  match n pieces:
    case _ Nil{}: {==}
    case 0n Con{+p,+rest}:
      +out = V.step(~D,~choose,ctx,G.draw(x,p))
      +f = W.branch(1n,y => 0n,out)
      add_parts(f,f,W.branch(0n,y => 0n,out),W.mass(~D,~choose,ctx,0n,rest,x),
        count(~D,~choose,~hit,ctx,BeforeReturn{},0n,rest,x),count(~D,~choose,~hit,ctx,AfterReturn{},0n,rest,x),
        last(out),first_loss_excursion_mass(~D,~choose,~hit,ctx,0n,rest,x))
    case 1n++k Con{+p,+rest}:
      +out = V.step(~D,~choose,ctx,G.draw(x,p))
      add_parts(W.branch(0n,+y => W.mass(~D,~choose,ctx,k,G.pieces(),y),out),
        W.branch(0n,+y => remainder(~D,~choose,~hit,ctx,BeforeReturn{},k,y),out),
        W.branch(0n,+y => remainder(~D,~choose,~hit,ctx,AfterReturn{},k,y),out),W.mass(~D,~choose,ctx,1n+k,rest,x),
        count(~D,~choose,~hit,ctx,BeforeReturn{},1n+k,rest,x),count(~D,~choose,~hit,ctx,AfterReturn{},1n+k,rest,x),
        at_draw(~D,~choose,~hit,ctx,k,out,+y => first_loss_excursion_mass(~D,~choose,~hit,ctx,k,G.pieces(),y)),
        first_loss_excursion_mass(~D,~choose,~hit,ctx,1n+k,rest,x))
