import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Equality.bend as Keys
import ../Tetris/Predecessor.bend as C
import ../Tetris/Process.bend as T
import ../Tetris/Safety.bend as S
import ../Tetris/RecoveryRank.bend as R
import ./RecoveryRankLaws.bend as Laws
import ./Arithmetic.bend as A
import ./ChoicePrefix.bend as Choice
import ./Policy.bend as Logic
import ./Safety.bend as H
import ./LossRank.bend as Loss

def any_exact(~D: Data, ~inside: D -> G.State -> Bool, ~goal: D -> G.State -> Bool,
  +n: Nat, +left: T.Choice, +right: T.Choice, +ctx: D) ->
  {R.reaches(~D, ~inside, ~goal,n,T.Any{left,right},ctx) ==
    S.either(R.reaches(~D, ~inside, ~goal,n,left,ctx),unit => R.reaches(~D, ~inside, ~goal,n,right,ctx)) : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: {==}

def all_exact(~D: Data, ~inside: D -> G.State -> Bool, ~goal: D -> G.State -> Bool,
  +n: Nat, +left: T.Choice, +right: T.Choice, +ctx: D) ->
  {R.reaches(~D, ~inside, ~goal,n,T.All{left,right},ctx) ==
    S.both(R.reaches(~D, ~inside, ~goal,n,left,ctx),unit => R.reaches(~D, ~inside, ~goal,n,right,ctx)) : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: {==}

def or_intro(+a: Bool, +b: Bool, hit: Either<&2,&2,{a == True{} : Bool},{b == True{} : Bool}>) ->
  {Bool.or(a,b) == True{} : Bool}:
  match hit:
    case Inl{yes}: Choice.or_left(a,b,yes)
    case Inr{yes}: Choice.or_right(a,b,yes)

def left_reply(~D: Data, ~inside: D -> G.State -> Bool, ~goal: D -> G.State -> Bool,
  +n: Nat, +left: T.Choice, +right: T.Choice, +ctx: D,
  hit: Either<&2,&2,{R.reaches(~D, ~inside, ~goal,n,left,ctx) == True{} : Bool},
    {R.reaches(~D, ~inside, ~goal,n,right,ctx) == True{} : Bool}>) ->
  {R.reaches(~D, ~inside, ~goal,n,T.Any{left,right},ctx) == True{} : Bool}:
  +a = R.reaches(~D, ~inside, ~goal,n,left,ctx)
  +b = R.reaches(~D, ~inside, ~goal,n,right,ctx)
  Choice.truth_from_equal(R.reaches(~D, ~inside, ~goal,n,T.Any{left,right},ctx),S.either(a,unit => b),
    any_exact(~D, ~inside, ~goal,n,left,right,ctx),H.either_from_or(a,b,or_intro(a,b,hit)))

def find_reply(~D: Data, ~inside: D -> G.State -> Bool, ~goal: D -> G.State -> Bool, +n: Nat, +ctx: D,
  +turn: G.Turn, +move: P.AtlasMove, moves: +List<P.AtlasMove>, listed: C.ActionMember(move,moves),
  live: {R.reaches(~D, ~inside, ~goal,n,T.outcome_choice(P.play_move(turn,move)),ctx) == True{} : Bool}) ->
  {R.reaches(~D, ~inside, ~goal,n,T.reply_choices(moves,turn),ctx) == True{} : Bool}:
  match moves:
    case Nil{}: Empty.absurd({R.reaches(~D, ~inside, ~goal,n,T.Known{False{}},ctx) == True{} : Bool},listed)
    case Con{+head,+tail}:
      match listed:
        case Inl{same}:
          left_reply(~D, ~inside, ~goal,n,T.outcome_choice(P.play_move(turn,head)),T.reply_choices(tail,turn),ctx,
            Inl{Choice.truth_from_equal(R.reaches(~D, ~inside, ~goal,n,T.outcome_choice(P.play_move(turn,head)),ctx),
              R.reaches(~D, ~inside, ~goal,n,T.outcome_choice(P.play_move(turn,move)),ctx),
              Equal.cong(P.AtlasMove,Bool,m => R.reaches(~D, ~inside, ~goal,n,T.outcome_choice(P.play_move(turn,m)),ctx),
                head,move,Equal.sym(P.AtlasMove,move,head,same)),live)})
        case Inr{later}:
          left_reply(~D, ~inside, ~goal,n,T.outcome_choice(P.play_move(turn,head)),T.reply_choices(tail,turn),ctx,
            Inr{find_reply(~D, ~inside, ~goal,n,ctx,turn,move,tail,later,live)})

def Child(~D: Data, ~inside: D -> G.State -> Bool, ~goal: D -> G.State -> Bool,
  ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool, +ctx: D, +n: Nat) -> Type:
  @+state:G.State -> {marked(ctx,state) == True{} : Bool} -> {Nat.is_le(rank(ctx,state),n) == True{} : Bool} ->
    {R.reaches(~D, ~inside, ~goal,n,T.Follow{state},ctx) == True{} : Bool}

def outcome_live(~D: Data, ~inside: D -> G.State -> Bool, ~goal: D -> G.State -> Bool,
  ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool,
  +ctx: D, +lo: Nat, +n: Nat, outcome: G.Outcome, ordered: {Nat.is_le(lo,1n+n) == True{} : Bool},
  reply: Laws.ReplyInto(~D, ~rank, ~marked,ctx,lo,outcome), prove: Child(~D, ~inside, ~goal, ~rank, ~marked,ctx,n)) ->
  {R.reaches(~D, ~inside, ~goal,n,T.outcome_choice(outcome),ctx) == True{} : Bool}:
  match outcome:
    case G.Played{+next,lines}:
      (member,lower) = reply
      +r = rank(ctx,next)
      prove(next,member,Loss.lower_rank(r,n,Loss.lt_from_succ(r,1n+n,A.le_trans(1n+r,lo,1n+n,A.lt_succ_le(r,lo,lower),ordered))))
    case G.Invalid{}: Empty.absurd({R.reaches(~D, ~inside, ~goal,n,T.Known{False{}},ctx) == True{} : Bool},reply)
    case G.TopOut{}: Empty.absurd({R.reaches(~D, ~inside, ~goal,n,T.Known{False{}},ctx) == True{} : Bool},reply)

def with_draw(~D: Data, ~inside: D -> G.State -> Bool, ~goal: D -> G.State -> Bool,
  ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool,
  +ctx: D, +lo: Nat, +n: Nat, drawn: Maybe<&2,G.Turn>, +tail: T.Choice,
  ordered: {Nat.is_le(lo,1n+n) == True{} : Bool},
  reply: Laws.RecoverDraw(~D, ~rank, ~marked,ctx,lo,drawn),
  tail_live: {R.reaches(~D, ~inside, ~goal,n,tail,ctx) == True{} : Bool}, prove: Child(~D, ~inside, ~goal, ~rank, ~marked,ctx,n)) ->
  {R.reaches(~D, ~inside, ~goal,n,S.draw_tree(drawn,tail),ctx) == True{} : Bool}:
  match drawn:
    case None{}: tail_live
    case Some{G.Turn{+board,+bag,+piece}}:
      (+move, checked) = reply
      (listed, descent) = checked
      +turn = {G.Turn{board,bag,piece} : G.Turn}
      +moves = C.actions(piece)
      +first = T.reply_choices(moves,turn)
      +a = R.reaches(~D, ~inside, ~goal,n,first,ctx)
      +b = R.reaches(~D, ~inside, ~goal,n,tail,ctx)
      Choice.truth_from_equal(R.reaches(~D, ~inside, ~goal,n,T.All{first,tail},ctx),S.both(a,unit => b),
        all_exact(~D, ~inside, ~goal,n,first,tail,ctx),H.both_from_and(a,b,Logic.and_intro(a,b,
          find_reply(~D, ~inside, ~goal,n,ctx,turn,move,moves,listed,
            outcome_live(~D, ~inside, ~goal, ~rank, ~marked,ctx,lo,n,P.play_move(turn,move),ordered,descent,prove)),tail_live)))

def true_leaf(~D: Data, ~inside: D -> G.State -> Bool, ~goal: D -> G.State -> Bool, n: Nat, ctx: D) ->
  {R.reaches(~D, ~inside, ~goal,n,T.Known{True{}},ctx) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: {==}

def every_draw(~D: Data, ~inside: D -> G.State -> Bool, ~goal: D -> G.State -> Bool,
  ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool,
  ~prove: @+ctx:D -> @+n:Nat -> Child(~D, ~inside, ~goal, ~rank, ~marked,ctx,n),
  +ctx: D, +lo: Nat, +n: Nat, +state: G.State, pieces: +List<G.Piece>,
  +ordered: {Nat.is_le(lo,1n+n) == True{} : Bool},
  evidence: Laws.RecoveryRows(~D, ~rank, ~marked,ctx,lo,state,pieces)) ->
  {R.reaches(~D, ~inside, ~goal,n,S.choices(pieces,state),ctx) == True{} : Bool}:
  match pieces:
    case Nil{}: true_leaf(~D, ~inside, ~goal,n,ctx)
    case Con{piece,+rest}:
      (head,tail) = evidence
      with_draw(~D, ~inside, ~goal, ~rank, ~marked,ctx,lo,n,G.draw(state,piece),S.choices(rest,state),ordered,head,
        every_draw(~D, ~inside, ~goal, ~rank, ~marked, ~prove,ctx,lo,n,state,rest,ordered,tail),prove(ctx,n))

def reached_goal(~D: Data, ~inside: D -> G.State -> Bool, ~goal: D -> G.State -> Bool, +depth: Nat, +ctx: D, +state: G.State,
  permitted: {inside(ctx,state) == True{} : Bool}, hit: {goal(ctx,state) == True{} : Bool}) ->
  {R.reaches(~D, ~inside, ~goal,depth,T.Follow{state},ctx) == True{} : Bool}:
  match depth:
    case 0n: H.both_from_and(inside(ctx,state),goal(ctx,state),Logic.and_intro(inside(ctx,state),goal(ctx,state),permitted,hit))
    case 1n+n:
      +a = inside(ctx,state)
      +b = goal(ctx,state)
      +c = R.reaches(~D, ~inside, ~goal,n,S.choices(G.pieces(),state),ctx)
      +either = S.either(b,unit => c)
      H.both_from_and(a,either,Logic.and_intro(a,either,permitted,H.either_from_or(b,c,Choice.or_left(b,c,hit))))

def AtRank(~D: Data, ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool,
  ~goal: D -> G.State -> Bool, +ctx: D, +state: G.State) -> Type:
  Either<&1, &1, {goal(ctx,state) == True{} : Bool}, {Nat.is_lt(0n,rank(ctx,state)) == True{} : Bool} &
    Laws.RecoveryRows(~D, ~rank, ~marked,ctx,rank(ctx,state),state,G.pieces())>

def zero_recovery(~D: Data, ~inside: D -> G.State -> Bool, ~goal: D -> G.State -> Bool,
  ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool,
  +ctx: D, +state: G.State, ordered: {Nat.is_le(rank(ctx,state),0n) == True{} : Bool},
  evidence: {inside(ctx,state) == True{} : Bool} & AtRank(~D, ~rank, ~marked, ~goal,ctx,state)) ->
  {R.reaches(~D, ~inside, ~goal,0n,T.Follow{state},ctx) == True{} : Bool}:
  (safe,choice) = evidence
  match choice:
    case Inl{hit}: reached_goal(~D, ~inside, ~goal,0n,ctx,state,safe,hit)
    case Inr{later}:
      (pos,rows) = later
      +bit = Nat.is_lt(0n,rank(ctx,state))
      Empty.absurd({R.reaches(~D, ~inside, ~goal,0n,T.Follow{state},ctx) == True{} : Bool},
        A.false_true(Equal.trans(Bool,False{},bit,True{},
          Equal.sym(Bool,bit,False{},Loss.le_zero(rank(ctx,state),ordered)),pos)))

def next_recovery(~D: Data, ~inside: D -> G.State -> Bool, ~goal: D -> G.State -> Bool,
  ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool,
  ~prove: @+ctx:D -> @+n:Nat -> Child(~D, ~inside, ~goal, ~rank, ~marked,ctx,n),
  +ctx: D, +state: G.State, +n: Nat, ordered: {Nat.is_le(rank(ctx,state),1n+n) == True{} : Bool},
  evidence: {inside(ctx,state) == True{} : Bool} & AtRank(~D, ~rank, ~marked, ~goal,ctx,state)) ->
  {R.reaches(~D, ~inside, ~goal,1n+n,T.Follow{state},ctx) == True{} : Bool}:
  (safe,choice) = evidence
  match choice:
    case Inl{hit}: reached_goal(~D, ~inside, ~goal,1n+n,ctx,state,safe,hit)
    case Inr{later}:
      (pos,rows) = later
      +a = inside(ctx,state)
      +b = goal(ctx,state)
      +c = R.reaches(~D, ~inside, ~goal,n,S.choices(G.pieces(),state),ctx)
      +either = S.either(b,unit => c)
      H.both_from_and(a,either,Logic.and_intro(a,either,safe,H.either_from_or(b,c,Choice.or_right(b,c,
        every_draw(~D, ~inside, ~goal, ~rank, ~marked, ~prove,ctx,rank(ctx,state),n,state,G.pieces(),ordered,rows)))))

def establish(~D: Data, ~inside: D -> G.State -> Bool, ~goal: D -> G.State -> Bool,
  ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool,
  ~certificate: Laws.Recovery(~D, ~inside, ~goal, ~rank, ~marked), +n: Nat, +ctx: D, +state: G.State,
  member: {marked(ctx,state) == True{} : Bool}, ordered: {Nat.is_le(rank(ctx,state),n) == True{} : Bool}) ->
  {R.reaches(~D, ~inside, ~goal,n,T.Follow{state},ctx) == True{} : Bool}:
  match n:
    case 0n: zero_recovery(~D, ~inside, ~goal, ~rank, ~marked,ctx,state,ordered,certificate(ctx,state,member))
    case 1n+k:
      next_recovery(~D, ~inside, ~goal, ~rank, ~marked,
        ~(c => h => s => m => within => establish(~D, ~inside, ~goal, ~rank, ~marked, ~certificate,h,c,s,m,within)),
        ctx,state,k,ordered,certificate(ctx,state,member))

def Laws.ranked_recovery_bound(D,inside,goal,rank,marked,certificate,ctx,state,member):
  establish(~D, ~inside, ~goal, ~rank, ~marked, ~certificate,rank(ctx,state),ctx,state,member,A.le_refl(rank(ctx,state)))

def Laws.ranked_positive_return(D,inside,goal,rank,marked,certificate,ctx,state,tail,admitted,first):
  +allowed = inside(ctx,state)
  +later = R.reaches(~D, ~inside, ~goal,tail,S.choices(G.pieces(),state),ctx)
  H.both_from_and(allowed,later,Logic.and_intro(allowed,later,admitted,
    every_draw(~D, ~inside, ~goal, ~rank, ~marked,
      ~(c => h => s => m => within => establish(~D, ~inside, ~goal, ~rank, ~marked, ~certificate,h,c,s,m,within)),
      ctx,1n+tail,tail,state,G.pieces(),A.le_refl(1n+tail),first)))
