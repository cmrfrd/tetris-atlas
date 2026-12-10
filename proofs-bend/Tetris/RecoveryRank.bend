import Base
import ./Game.bend as G
import ./Process.bend as T
import ./Safety.bend as S

# Stop on an admitted target immediately. Otherwise spend one move before
# checking the next state. The target can restrict returns to bag boundaries.
def reaches(~D: Data, ~inside: D -> G.State -> Bool, ~goal: D -> G.State -> Bool, +depth: Nat, choice: T.Choice, +ctx: D) -> Bool:
  match depth choice:
    case _ T.Known{value}: value
    case 0n T.Follow{+state}: S.both(inside(ctx,state), unit => goal(ctx,state))
    case 1n+n T.Follow{+state}:
      S.both(inside(ctx,state), unit => S.either(goal(ctx,state),
        unit => reaches(~D, ~inside, ~goal, n, S.choices(G.pieces(),state), ctx)))
    case +n T.Any{left,right}:
      S.either(reaches(~D, ~inside, ~goal,n,left,ctx), unit => reaches(~D, ~inside, ~goal,n,right,ctx))
    case +n T.All{left,right}:
      S.both(reaches(~D, ~inside, ~goal,n,left,ctx), unit => reaches(~D, ~inside, ~goal,n,right,ctx))

# A return from a core member spends one move before accepting a goal.
def returns(~D: Data, ~inside: D -> G.State -> Bool, ~goal: D -> G.State -> Bool,
  +tail: Nat, +ctx: D, +state: G.State) -> Bool:
  S.both(inside(ctx,state),
    unit => reaches(~D, ~inside, ~goal,tail,S.choices(G.pieces(),state),ctx))
