import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Safety.bend as S
import ../Tetris/RecoveryRank.bend as R
import ../Tetris/Predecessor.bend as C
import ../Tetris/Process.bend as T

# 19. Choice across horizons

def ReplyInto(~D: Data, ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool,
  +ctx: D, +before: Nat, outcome: G.Outcome) -> Type:
  match outcome:
    case G.Played{+state, lines}: {marked(ctx,state) == True{} : Bool} & {Nat.is_lt(rank(ctx,state), before) == True{} : Bool}
    case _: Empty

def RecoverDraw(~D: Data, ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool,
  +ctx: D, +before: Nat, drawn: Maybe<&2,G.Turn>) -> Type:
  match drawn:
    case None{}: Unit
    case Some{+turn}: Exists(P.AtlasMove, move => C.ActionMember(move,C.actions(S.current(turn))) &
      ReplyInto(~D, ~rank, ~marked, ctx, before, P.play_move(turn,move)))

def RecoveryRows(~D: Data, ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool,
  +ctx: D, +before: Nat, +state: G.State, pieces: +List<G.Piece>) -> Type:
  match pieces:
    case Nil{}: Unit
    case Con{piece, rest}:
      RecoverDraw(~D, ~rank, ~marked, ctx,before,G.draw(state,piece)) &
      RecoveryRows(~D, ~rank, ~marked, ctx,before,state,rest)

def Recovery(~D: Data, ~inside: D -> G.State -> Bool, ~goal: D -> G.State -> Bool,
  ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool) -> Type:
  @+ctx:D -> @+state:G.State -> {marked(ctx,state) == True{} : Bool} ->
    {inside(ctx,state) == True{} : Bool} &
    Either<&1, &1, {goal(ctx,state) == True{} : Bool},
      {Nat.is_lt(0n,rank(ctx,state)) == True{} : Bool} &
      RecoveryRows(~D, ~rank, ~marked,ctx,rank(ctx,state),state,G.pieces())>

# Guarantees: a ranked response for every reveal forces safe arrival at the target
# within the state's rank, allowing different branches to stop at different times.
# Why it matters: a recovery policy can reuse the closed bank at its first arrival.
law ranked_recovery_bound:
  for ~D: Data
  for ~inside: D -> G.State -> Bool
  for ~goal: D -> G.State -> Bool
  for ~rank: D -> G.State -> Nat
  for ~marked: D -> G.State -> Bool
  for ~certificate: Recovery(~D, ~inside, ~goal, ~rank, ~marked)
  for +ctx: D
  for +state: G.State
  for member: {marked(ctx,state) == True{} : Bool}
  {R.reaches(~D, ~inside, ~goal,rank(ctx,state),T.Follow{state},ctx) == True{} : Bool}

# Guarantees: one chosen step for every available reveal, followed by ranked recovery,
# forces a new arrival in at most one plus the tail budget.
# Why it matters: a core member cannot satisfy its own renewal obligation at time zero.
law ranked_positive_return:
  for ~D: Data
  for ~inside: D -> G.State -> Bool
  for ~goal: D -> G.State -> Bool
  for ~rank: D -> G.State -> Nat
  for ~marked: D -> G.State -> Bool
  for ~certificate: Recovery(~D, ~inside, ~goal, ~rank, ~marked)
  for +ctx: D
  for +state: G.State
  for +tail: Nat
  for admitted: {inside(ctx,state) == True{} : Bool}
  for first: RecoveryRows(~D, ~rank, ~marked,ctx,1n+tail,state,G.pieces())
  {R.returns(~D, ~inside, ~goal,tail,ctx,state) == True{} : Bool}
