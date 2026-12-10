import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Process.bend as T
import ../Tetris/Predecessor.bend as C
import ../Tetris/Safety.bend as S

# 19. Choice across horizons

def DropsRank(~D: Data, ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool, +ctx: D, +bound: Nat, outcome: G.Outcome) -> Type:
  match outcome:
    case G.Played{+next, lines}: {marked(ctx,next) == True{} : Bool} & {Nat.is_lt(rank(ctx, next), bound) == True{} : Bool}
    case _: Unit

def RepliesDescend(~D: Data, ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool, +ctx: D, +bound: Nat, +turn: G.Turn, moves: +List<P.AtlasMove>) -> Type:
  match moves:
    case Nil{}: Unit
    case Con{move, rest}:
      DropsRank(~D, ~rank, ~marked, ctx, bound, P.play_move(turn, move)) &
      RepliesDescend(~D, ~rank, ~marked, ctx, bound, turn, rest)

def LosingDraw(~D: Data, ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool, +ctx: D, +state: G.State) -> Type:
  {Nat.is_lt(0n, rank(ctx,state)) == True{} : Bool} &
  Exists(G.Piece, piece => Exists(G.Turn, turn =>
    {G.draw(state, piece) == Some{turn} : Maybe<&2, G.Turn>} &
    RepliesDescend(~D, ~rank, ~marked, ctx, rank(ctx, state), turn, C.actions(S.current(turn)))))

def RankedLoss(~D: Data, ~admit: D -> G.State -> Bool, ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool) -> Type:
  @+ctx:D -> @+state:G.State -> {marked(ctx,state) == True{} : Bool} ->
    Either<&1, &1, {admit(ctx, state) == False{} : Bool}, LosingDraw(~D, ~rank, ~marked, ctx, state)>

# Guarantees: an allowed revealed piece with no surviving reply refutes the next horizon.
# Why it matters: an unavailable reveal cannot stand in for a legal adversarial draw.
law losing_draw_refutes:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for +ctx: D
  for +state: G.State
  for +piece: G.Piece
  for +turn: G.Turn
  for +depth: Nat
  for drawn: {G.draw(state, piece) == Some{turn} : Maybe<&2,G.Turn>}
  for miss: {S.evaluate(~D, ~admit, depth, T.reply_choices(C.actions(S.current(turn)), turn), ctx) == False{} : Bool}
  {S.survives(~D, ~admit, 1n+depth, ctx, state) == False{} : Bool}

# Guarantees: a local ranked adversary proves a finite loss bound on admitted or excluded states.
# Why it matters: one legal draw can explain a family-wide defeat without re-running a global search.
law ranked_loss_bound:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for ~rank: D -> G.State -> Nat
  for ~marked: D -> G.State -> Bool
  for ~certificate: RankedLoss(~D, ~admit, ~rank, ~marked)
  for +ctx: D
  for +state: G.State
  for member: {marked(ctx,state) == True{} : Bool}
  {S.survives(~D, ~admit, rank(ctx, state), ctx, state) == False{} : Bool}

# Guarantees: a checked cutoff at any smaller depth also refutes the larger horizon.
law ranked_loss_at_least:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for ~rank: D -> G.State -> Nat
  for ~marked: D -> G.State -> Bool
  for ~certificate: RankedLoss(~D, ~admit, ~rank, ~marked)
  for +ctx: D
  for +state: G.State
  for +depth: Nat
  for member: {marked(ctx,state) == True{} : Bool}
  for within: {Nat.is_le(rank(ctx,state),depth) == True{} : Bool}
  {S.survives(~D, ~admit, depth, ctx, state) == False{} : Bool}

# Guarantees: if two legal reveals cannot both have a surviving reply,
# one of them refutes the next horizon.
# Why it matters: pairwise geometric incompatibility suffices to eliminate a state.
law incompatible_reveals_refute:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for +ctx: D
  for +state: G.State
  for +left: G.Piece
  for +right: G.Piece
  for +a: G.Turn
  for +b: G.Turn
  for +depth: Nat
  for drawn_left: {G.draw(state,left) == Some{a} : Maybe<&2,G.Turn>}
  for drawn_right: {G.draw(state,right) == Some{b} : Maybe<&2,G.Turn>}
  for exclusive: {Bool.and(
    S.evaluate(~D,~admit,depth,T.reply_choices(C.actions(S.current(a)),a),ctx),
    S.evaluate(~D,~admit,depth,T.reply_choices(C.actions(S.current(b)),b),ctx)) == False{} : Bool}
  {S.survives(~D,~admit,1n+depth,ctx,state) == False{} : Bool}
