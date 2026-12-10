import Base
import ./Game.bend as G
import ./Predecessor.bend as C
import ./Process.bend as T
import ./Safety.bend as S

def length(pieces: +List<G.Piece>) -> Nat:
  match pieces:
    case Nil{}: 0n
    case Con{piece, rest}: 1n+length(rest)

# Rejected draws make a suffix inconclusive. They cannot refute survival.
def reply(drawn: Maybe<&2, G.Turn>) -> T.Choice:
  match drawn:
    case None{}: T.Known{True{}}
    case Some{G.Turn{+board, +bag, +piece}}:
      T.reply_choices(C.actions(piece), G.Turn{board, bag, piece})

def evaluate(~D: Data, ~admit: D -> G.State -> Bool, pieces: +List<G.Piece>, tree: T.Choice, +ctx: D) -> Bool:
  match pieces tree:
    case _ T.Known{bit}: bit
    case Nil{} T.Follow{state}: admit(ctx, state)
    case Con{piece, rest} T.Follow{+state}:
      S.both(admit(ctx, state),
        unit => evaluate(~D, ~admit, rest, reply(G.draw(state, piece)), ctx))
    case +todo T.All{left, right}:
      S.both(evaluate(~D, ~admit, todo, left, ctx), unit => evaluate(~D, ~admit, todo, right, ctx))
    case +todo T.Any{left, right}:
      S.either(evaluate(~D, ~admit, todo, left, ctx), unit => evaluate(~D, ~admit, todo, right, ctx))

def possible(~D: Data, ~admit: D -> G.State -> Bool, pieces: +List<G.Piece>, ctx: D, state: G.State) -> Bool:
  evaluate(~D, ~admit, pieces, T.Follow{state}, ctx)
