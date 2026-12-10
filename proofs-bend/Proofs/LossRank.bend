import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C
import ../Tetris/Process.bend as T
import ../Tetris/Safety.bend as S
import ./LossRankLaws.bend as Laws
import ./Safety.bend as H
import ./SafetySymmetry.bend as Rows
import ./Arithmetic.bend as A
import ./Choice.bend as Choice
import ./Equality.bend as E
import ./Bag.bend as Bag
import ./Policy.bend as PolicyProof

def transport_row(~D: Data, ~admit: D -> G.State -> Bool, +ctx: D, +depth: Nat, +draw: Maybe<&2,G.Turn>, +turn: G.Turn,
  drawn: {draw == Some{turn} : Maybe<&2,G.Turn>}, checked: Rows.HasRow(~D, ~admit, depth, ctx, draw)) ->
  Rows.HasRow(~D, ~admit, depth, ctx, Some{turn}):
  %drawn : Rows.HasRow(~D, ~admit, depth, ctx, _)
  checked

def losing_row(~D: Data, ~admit: D -> G.State -> Bool, +ctx: D, +state: G.State, +piece: G.Piece, +turn: G.Turn, +depth: Nat,
  drawn: {G.draw(state, piece) == Some{turn} : Maybe<&2,G.Turn>},
  choice_live: {S.evaluate(~D, ~admit, depth, S.choices(G.pieces(), state), ctx) == True{} : Bool}) ->
  {Rows.row(~D, ~admit, depth, ctx, turn) == True{} : Bool}:
  transport_row(~D, ~admit, ctx, depth, G.draw(state,piece), turn, drawn,
    Rows.at_draw(~D, ~admit, depth, ctx, state, piece, G.pieces(), Bag.piece_member(piece), choice_live))

def Laws.losing_draw_refutes(D, admit, ctx, state, piece, turn, depth, drawn, miss):
  +a = admit(ctx, state)
  +b = S.evaluate(~D, ~admit, depth, S.choices(G.pieces(), state), ctx)
  Choice.false_later(Rows.row(~D, ~admit, depth, ctx, turn), S.survives(~D, ~admit, 1n+depth, ctx, state), miss,
    live => losing_row(~D, ~admit, ctx, state, piece, turn, depth, drawn, E.and_right(a, b, H.both_to_and(a,b,live))))

def bad_admission(~D: Data, ~admit: D -> G.State -> Bool, +ctx: D, +state: G.State, +depth: Nat,
  reject: {admit(ctx, state) == False{} : Bool}) ->
  {S.survives(~D, ~admit, depth, ctx, state) == False{} : Bool}:
  match depth:
    case 0n: reject
    case 1n+n:
      %Equal.sym(Bool, admit(ctx,state), False{}, reject) :
        {S.both(_, unit => S.evaluate(~D, ~admit, n, S.choices(G.pieces(), state), ctx)) == False{} : Bool}
      {==}

def keep_false(first: Bool, +last: Bool, no: {first == False{} : Bool}, tail: {last == False{} : Bool}) ->
  {S.either(first, unit => last) == False{} : Bool}:
  match first:
    case False{}: tail
    case True{}: Empty.absurd({True{} == False{} : Bool}, A.false_true(Equal.sym(Bool,True{},False{},no)))

def ChildLoss(~D: Data, ~admit: D -> G.State -> Bool, ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool, +ctx: D, +n: Nat) -> Type:
  @+state:G.State -> {marked(ctx,state) == True{} : Bool} -> {Nat.is_le(rank(ctx,state), n) == True{} : Bool} ->
    {S.survives(~D, ~admit, n, ctx, state) == False{} : Bool}

def lower_rank(+child: Nat, +depth: Nat, lower: {Nat.is_lt(child, 1n+depth) == True{} : Bool}) ->
  {Nat.is_le(child, depth) == True{} : Bool}:
  A.lt_succ_le(child,1n+depth,lower)

def outcome_false(~D: Data, ~admit: D -> G.State -> Bool, ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool, +ctx: D, +depth: Nat,
  outcome: G.Outcome, lower: Laws.DropsRank(~D, ~rank, ~marked, ctx, 1n+depth, outcome), prove: ChildLoss(~D, ~admit, ~rank, ~marked, ctx, depth)) ->
  {S.evaluate(~D, ~admit, depth, T.outcome_choice(outcome), ctx) == False{} : Bool}:
  match outcome:
    case G.Played{+next, lines}:
      (member, decreases) = lower
      prove(next, member, lower_rank(rank(ctx,next), depth, decreases))
    case G.Invalid{}: H.known(~D, ~admit, depth, False{}, ctx)
    case G.TopOut{}: H.known(~D, ~admit, depth, False{}, ctx)

def bad_replies(~D: Data, ~admit: D -> G.State -> Bool, ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool,
  ~prove: @+ctx:D -> @+n:Nat -> ChildLoss(~D, ~admit, ~rank, ~marked, ctx, n),
  +ctx: D, +depth: Nat, +turn: G.Turn, moves: +List<P.AtlasMove>,
  checked: Laws.RepliesDescend(~D, ~rank, ~marked, ctx, 1n+depth, turn, moves)) ->
  {S.evaluate(~D, ~admit, depth, T.reply_choices(moves,turn),ctx) == False{} : Bool}:
  match moves:
    case Nil{}: H.known(~D, ~admit, depth, False{}, ctx)
    case Con{+move,+rest}:
      (drop, tail) = checked
      +left = T.outcome_choice(P.play_move(turn,move))
      +right = T.reply_choices(rest,turn)
      Equal.trans(Bool, S.evaluate(~D, ~admit, depth, T.Any{left,right},ctx),
        S.either(S.evaluate(~D, ~admit, depth,left,ctx), unit => S.evaluate(~D, ~admit,depth,right,ctx)),
        False{}, H.eval_any(~D, ~admit,depth,left,right,ctx),
        keep_false(S.evaluate(~D, ~admit,depth,left,ctx), S.evaluate(~D, ~admit,depth,right,ctx),
          outcome_false(~D, ~admit, ~rank, ~marked,ctx,depth,P.play_move(turn,move),drop,prove(ctx,depth)),
          bad_replies(~D, ~admit, ~rank, ~marked, ~prove,ctx,depth,turn,rest,tail)))

def lt_from_succ(+a: Nat, +b: Nat, ordered: {Nat.is_le(1n+a,b) == True{} : Bool}) ->
  {Nat.is_lt(a,b) == True{} : Bool}:
  match a b:
    case 0n 0n: ordered
    case 0n 1n+y: {==}
    case 1n+x 0n: ordered
    case 1n+x 1n+y: lt_from_succ(x,y,ordered)

def lift_drop(~D: Data, ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool, +ctx: D, +lo: Nat, +hi: Nat,
  ordered: {Nat.is_le(lo,hi) == True{} : Bool}, outcome: G.Outcome, checked: Laws.DropsRank(~D, ~rank, ~marked, ctx, lo, outcome)) ->
  Laws.DropsRank(~D, ~rank, ~marked, ctx, hi, outcome):
  match outcome:
    case G.Played{next, lines}:
      (member, lower) = checked
      +r = rank(ctx,next)
      (member, lt_from_succ(r,hi,A.le_trans(1n+r,lo,hi,A.lt_succ_le(r,lo,lower),ordered)))
    case G.Invalid{}: Unit{}
    case G.TopOut{}: Unit{}

def extend_rank(~D: Data, ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool, +ctx: D,
  +lo: Nat, +hi: Nat, +turn: G.Turn, moves: +List<P.AtlasMove>,
  +ordered: {Nat.is_le(lo,hi) == True{} : Bool}, proven: Laws.RepliesDescend(~D, ~rank, ~marked, ctx, lo, turn, moves)) ->
  Laws.RepliesDescend(~D, ~rank, ~marked, ctx, hi, turn, moves):
  match moves:
    case Nil{}: Unit{}
    case Con{move,rest}:
      (first,tail) = proven
      (lift_drop(~D, ~rank, ~marked, ctx,lo,hi,ordered,P.play_move(turn,move),first),
        extend_rank(~D, ~rank, ~marked, ctx,lo,hi,turn,rest,ordered,tail))

def le_zero(n: Nat, ordered: {Nat.is_le(n,0n) == True{} : Bool}) -> {Nat.is_lt(0n,n) == False{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+rest: Empty.absurd({True{} == False{} : Bool},A.false_true(ordered))

def positive(~D: Data, ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool, +ctx: D, +state: G.State, info: Laws.LosingDraw(~D, ~rank, ~marked, ctx, state)) -> {Nat.is_lt(0n,rank(ctx,state)) == True{} : Bool}:
  (yes, rest) = info
  yes

def zero_loss(~D: Data, ~admit: D -> G.State -> Bool, ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool,
  +ctx: D, +state: G.State, ordered: {Nat.is_le(rank(ctx,state),0n) == True{} : Bool},
  choice: Either<&1, &1, {admit(ctx,state) == False{} : Bool}, Laws.LosingDraw(~D, ~rank, ~marked, ctx, state)>) ->
  {S.survives(~D, ~admit, 0n,ctx,state) == False{} : Bool}:
  match choice:
    case Inl{reject}: reject
    case Inr{draw}:
      +bit = Nat.is_lt(0n,rank(ctx,state))
      Empty.absurd({admit(ctx,state) == False{} : Bool},
        A.false_true(Equal.trans(Bool,False{},bit,True{},
          Equal.sym(Bool,bit,False{},le_zero(rank(ctx,state),ordered)), positive(~D, ~rank, ~marked,ctx,state,draw))))

def next_loss(~D: Data, ~admit: D -> G.State -> Bool, ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool,
  ~prove: @+ctx:D -> @+n:Nat -> ChildLoss(~D, ~admit, ~rank, ~marked, ctx, n),
  +ctx: D, +state: G.State, +depth: Nat, ordered: {Nat.is_le(rank(ctx,state),1n+depth) == True{} : Bool},
  choice: Either<&1, &1, {admit(ctx,state) == False{} : Bool}, Laws.LosingDraw(~D, ~rank, ~marked, ctx, state)>) ->
  {S.survives(~D, ~admit, 1n+depth,ctx,state) == False{} : Bool}:
  match choice:
    case Inl{reject}: bad_admission(~D, ~admit,ctx,state,1n+depth,reject)
    case Inr{won}:
      (pos, draws) = won
      (+piece, picked) = draws
      (+turn, found) = picked
      (drawn, checked) = found
      +moves = C.actions(S.current(turn))
      Laws.losing_draw_refutes(~D, ~admit,ctx,state,piece,turn,depth,drawn,
        bad_replies(~D, ~admit, ~rank, ~marked, ~prove,ctx,depth,turn,moves,
          extend_rank(~D, ~rank, ~marked,ctx,rank(ctx,state),1n+depth,turn,moves,ordered,checked)))

def prove_cutoff(~D: Data, ~admit: D -> G.State -> Bool, ~rank: D -> G.State -> Nat, ~marked: D -> G.State -> Bool,
  ~certificate: Laws.RankedLoss(~D, ~admit, ~rank, ~marked), +depth: Nat, +ctx: D, +state: G.State,
  member: {marked(ctx,state) == True{} : Bool}, ordered: {Nat.is_le(rank(ctx,state),depth) == True{} : Bool}) ->
  {S.survives(~D, ~admit,depth,ctx,state) == False{} : Bool}:
  match depth:
    case 0n: zero_loss(~D, ~admit, ~rank, ~marked,ctx,state,ordered,certificate(ctx,state,member))
    case 1n+n:
      next_loss(~D, ~admit, ~rank, ~marked,
        ~(c => k => s => m => bound => prove_cutoff(~D, ~admit, ~rank, ~marked, ~certificate, k,c,s,m,bound)),
        ctx,state,n,ordered,certificate(ctx,state,member))

def Laws.ranked_loss_bound(D,admit,rank,marked,certificate,ctx,state,member):
  prove_cutoff(~D, ~admit, ~rank, ~marked, ~certificate, rank(ctx,state),ctx,state,member,A.le_refl(rank(ctx,state)))

def Laws.ranked_loss_at_least(D,admit,rank,marked,certificate,ctx,state,depth,member,within):
  prove_cutoff(~D, ~admit, ~rank, ~marked, ~certificate,depth,ctx,state,member,within)

def exclusive_rows(~D: Data, ~admit: D -> G.State -> Bool,
  +ctx: D, +state: G.State, +left: G.Piece, +right: G.Piece, +a: G.Turn, +b: G.Turn, +depth: Nat,
  drawn_left: {G.draw(state,left) == Some{a} : Maybe<&2,G.Turn>},
  drawn_right: {G.draw(state,right) == Some{b} : Maybe<&2,G.Turn>},
  +live: {S.evaluate(~D,~admit,depth,S.choices(G.pieces(),state),ctx) == True{} : Bool}) ->
  {Bool.and(Rows.row(~D,~admit,depth,ctx,a),Rows.row(~D,~admit,depth,ctx,b)) == True{} : Bool}:
  +first = Rows.row(~D,~admit,depth,ctx,a)
  +second = Rows.row(~D,~admit,depth,ctx,b)
  +left_live = losing_row(~D,~admit,ctx,state,left,a,depth,drawn_left,live)
  +right_live = losing_row(~D,~admit,ctx,state,right,b,depth,drawn_right,live)
  PolicyProof.and_intro(first,second,left_live,right_live)

def Laws.incompatible_reveals_refute(D,admit,ctx,state,left,right,a,b,depth,drawn_left,drawn_right,exclusive):
  +first = Rows.row(~D,~admit,depth,ctx,a)
  +second = Rows.row(~D,~admit,depth,ctx,b)
  +allowed = admit(ctx,state)
  +draws = S.evaluate(~D,~admit,depth,S.choices(G.pieces(),state),ctx)
  Choice.false_later(Bool.and(first,second),S.survives(~D,~admit,1n+depth,ctx,state),exclusive,
    live => exclusive_rows(~D,~admit,ctx,state,left,right,a,b,depth,drawn_left,drawn_right,
      E.and_right(allowed,draws,H.both_to_and(allowed,draws,live))))
