import Base
import ../Tetris/Game.bend as G
import ../Tetris/Equality.bend as E
import ../Tetris/BoundaryFamily.bend as F
import ../Proofs/ViabilityClasses.bend as V
import ../Proofs/ViabilityGame.bend as Game
# Supplies the closed models for the abstract class theorems.
import ./ViabilityClasses.bend as Classes

# Guarantees: at empty, a listed exhausted state passes while the initial mask and absent target fail.
# Why it matters: a full mask agrees on the next draw but cannot satisfy an endpoint check.
law viability_game_endpoint:
  {Game.run([G.empty()],0n,F.Node{G.State{G.empty(),0}}) == True{} : Bool} &
  {Game.run([G.empty()],0n,F.Node{G.init()}) == False{} : Bool} &
  {Game.run([],0n,F.Node{G.State{G.empty(),0}}) == False{} : Bool}
def viability_game_endpoint():
  ({==},{==},{==})

# Use the concrete monotonicity proof in a class theorem. Even a single
# class covering the whole domain can never contradict an upper exclusion.
def constant(b: G.Board) -> Nat:
  0n

def covers(~d: +List<G.Board>, +b: G.Board, in_domain: E.Member(G.Board,b,d)) ->
  E.Member(Nat,constant(b),[0n]):
  Inl{{==}}

# Guarantees: a one-class partition preserves the bounds over every finite board list.
# Why it matters: the generic comparison runs with an explicit cover and the game operator.
law viability_game_one_class:
  for ~d: +List<G.Board>
  for +n: Nat
  V.Sub(~G.Board,Game.lower(~d,~constant,[0n]),
    V.region(~G.Board,~d,~constant,~Game.bag,~V.Upper{},[0n],n))
def viability_game_one_class(d,n):
  Game.viability_game_bounds(~d,~constant,~[0n],~covers(~d),n)
