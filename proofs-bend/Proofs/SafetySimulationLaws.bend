import Base
import ../Tetris/Game.bend as G
import ../Tetris/Process.bend as T
import ../Tetris/Safety.bend as S

# 19. Choice across horizons

# A local proof describes why one choice tree implies the other. Leaves carry
# the proposed relation. The caller supplies the next-round proof for each
# related pair, allowing induction on the queried number of future moves.
type Derivation is Data:
  FalseLeaf{}
  TrueLeaf{}
  Follow{}
  Both{first: Derivation, second: Derivation}
  EitherReply{first: Derivation, second: Derivation}
  PickFirst{next: Derivation}
  PickSecond{next: Derivation}
  RequireFirst{next: Derivation}
  RequireSecond{next: Derivation}

def Lift(~related: G.State -> G.State -> Data, proof: Derivation, +left: T.Choice, +right: T.Choice) -> Data:
  match proof left right:
    case FalseLeaf{} T.Known{bit} _: {bit == False{} : Bool}
    case TrueLeaf{} T.Known{a} T.Known{b}: {a == b : Bool}
    case Follow{} T.Follow{a} T.Follow{b}: related(a, b)
    case Both{first, second} T.All{a, b} T.All{c, d}:
      Sigma<&2, &2, Lift(~related, first, a, c), _ => Lift(~related, second, b, d)>
    case EitherReply{first, second} T.Any{a, b} r:
      Sigma<&2, &2, Lift(~related, first, a, r), _ => Lift(~related, second, b, r)>
    case PickFirst{next} l T.Any{c, d}: Lift(~related, next, l, c)
    case PickSecond{next} l T.Any{c, d}: Lift(~related, next, l, d)
    case RequireFirst{next} T.All{a, b} r: Lift(~related, next, a, r)
    case RequireSecond{next} T.All{a, b} r: Lift(~related, next, b, r)
    case _ _ _: Empty

def Admission(~D: Data, ~admit: D -> G.State -> Bool, ~related: G.State -> G.State -> Data) -> Type:
  @+ctx: D -> @+worse: G.State -> @+better: G.State -> related(worse, better) ->
    {admit(ctx, worse) == True{} : Bool} -> {admit(ctx, better) == True{} : Bool}

def Simulation(~related: G.State -> G.State -> Data) -> Type:
  @+worse: G.State -> @+better: G.State -> related(worse, better) ->
    Sigma<&2, &2, Derivation, proof => Lift(~related, proof, S.choices(G.pieces(), worse), S.choices(G.pieces(), better))>

# Guarantees: matching local choices and preserving admission transports every finite survival horizon.
# Why it matters: a one-way relation can prove dominance without computing either exact value.
law safety_simulation:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for ~related: G.State -> G.State -> Data
  for ~admission: Admission(~D, ~admit, ~related)
  for ~step: Simulation(~related)
  for +context: D
  for +worse: G.State
  for +better: G.State
  for +depth: Nat
  for pair: related(worse, better)
  for live: {S.survives(~D, ~admit, depth, context, worse) == True{} : Bool}
  {S.survives(~D, ~admit, depth, context, better) == True{} : Bool}

