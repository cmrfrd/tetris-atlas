import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as S
import ../Tetris/History.bend as H
import ../Tetris/Return.bend as R
import ../Tetris/Occupancy.bend as O
import ../Tetris/Placement.bend as P
import ../Tetris/HeightEnvelope.bend as E
import ./BoardHeight.bend as Height
import ./OccupancyDrop.bend as Packed
import ./Arithmetic.bend as A
import ./PotentialCount.bend as N
import ./History.bend as HistoryArithmetic
import ./Capacity.bend as Capacity
import ./Clearing.bend as Clearing
import ./Bag.bend as Bag
import ./GameHistory.bend as GameHistory
import ./StateHistory.bend as StateHistory
import ./Limits.bend as Limits

def pick_successor(+a: Nat, +b: Nat, first: Bool) -> {E.pick(1n+a,1n+b,first) == 1n+E.pick(a,b,first) : Nat}:
  match first:
    case True{}: {==}
    case False{}: {==}

def minimum_exact(+a: Nat, +b: Nat) -> {E.minimum(a,b) == Nat.min(a,b) : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+p: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+q:
      Equal.trans(Nat,E.minimum(1n+p,1n+q),1n+E.minimum(p,q),1n+Nat.min(p,q),pick_successor(p,q,Nat.is_le(p,q)),
        Equal.cong(Nat,Nat,value => 1n+value,E.minimum(p,q),Nat.min(p,q),minimum_exact(p,q)))

def minimum_lower(+k: Nat, +a: Nat, +b: Nat,
  ka: {Nat.is_le(k,a) == True{} : Bool}, kb: {Nat.is_le(k,b) == True{} : Bool}) -> {Nat.is_le(k,E.minimum(a,b)) == True{} : Bool}:
  %Equal.sym(Nat,E.minimum(a,b),Nat.min(a,b),minimum_exact(a,b)) : {Nat.is_le(k,_) == True{} : Bool}
  A.min_lower(k,a,b,ka,kb)

# This postcondition retains the exact merged height through success projection.
def ExactOutcome(+merged: Nat, outcome: G.Outcome) -> Type:
  match outcome:
    case G.Invalid{}: Unit
    case G.TopOut{}: Unit
    case G.Played{G.State{board,remaining},lines}:
      {merged == Nat.add(R.board_height(board),lines) : Nat}

def exact_finish_if(+merged: Nat, +board: G.Board, remaining: U32, +count: Nat, lost: Bool,
  balance: {Nat.add(R.board_height(board),count) == merged : Nat}) -> ExactOutcome(merged,G.finish_if(board,remaining,count,lost)):
  match lost:
    case True{}: Unit{}
    case False{}: Equal.sym(Nat,Nat.add(R.board_height(board),count),merged,balance)

def exact_finish(+merged: Nat, remaining: U32, cleared: G.Board & Nat,
  balance: {Nat.add(R.board_height(O.result(cleared)),S.lines(cleared)) == merged : Nat}) -> ExactOutcome(merged,G.finish(remaining,cleared)):
  match cleared:
    case (+board,+count): exact_finish_if(merged,board,remaining,count,G.is_lost(board),balance)

def exact_play_if(+board: G.Board, remaining: U32, +shape: G.Shape, +column: Nat, valid: Bool,
  packed: Packed.MergeWhenFits(board,shape,column), aligned: {valid == Nat.is_le(column,Nat.sub(10n,P.shape_width(shape))) : Bool}) ->
  ExactOutcome(R.board_height(G.merge(board,shape,column)),G.play_if(board,remaining,shape,column,valid)):
  match valid:
    case False{}: Unit{}
    case True{}:
      +placed = G.merge(board,shape,column)
      +mask = G.full_rows(placed)
      exact_finish(R.board_height(placed),remaining,G.clear(4n,mask,placed,0n,U32.is_zero(mask)),
        Height.clear_actual(4n,placed,packed(Equal.sym(Bool,True{},Nat.is_le(column,Nat.sub(10n,P.shape_width(shape))),aligned))))

def exact_play_shape(+board: G.Board, remaining: U32, +shape: G.Shape, +column: Nat,
  packed: Packed.MergeWhenFits(board,shape,column)) ->
  ExactOutcome(R.board_height(G.merge(board,shape,column)),G.play_shape(board,remaining,shape,column)):
  match shape:
    case G.Shape{a,b,c,d,+width}:
      exact_play_if(board,remaining,G.Shape{a,b,c,d,width},column,Nat.is_le(column,Nat.sub(10n,width)),packed,{==})

def exact_play(+board: G.Board, remaining: U32, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  packed: {O.packed(board) == True{} : Bool}) ->
  ExactOutcome(R.board_height(G.merge(board,G.shape(piece,rotation),column)),G.play(G.Turn{board,remaining,piece},rotation,column)):
  exact_play_shape(board,remaining,G.shape(piece,rotation),column,fits => Packed.packed_merge(board,piece,rotation,column,packed,fits))

def exact_transfer(+merged: Nat, +outcome: G.Outcome, +next: G.State, +lines: Nat,
  accepted: {outcome == G.Played{next,lines} : G.Outcome}, equal: ExactOutcome(merged,outcome)) ->
  {merged == Nat.add(R.board_height(S.state_board(next)),lines) : Nat}:
  match next:
    case G.State{board,remaining}:
      %accepted : ExactOutcome(merged,_)
      equal

def successful_merge(+board: G.Board, +remaining: U32, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  packed: {O.packed(board) == True{} : Bool}, accepted: {G.play(G.Turn{board,remaining,piece},rotation,column) == G.Played{next,lines} : G.Outcome}) ->
  {R.board_height(G.merge(board,G.shape(piece,rotation),column)) == Nat.add(R.board_height(S.state_board(next)),lines) : Nat}:
  exact_transfer(R.board_height(G.merge(board,G.shape(piece,rotation),column)),G.play(G.Turn{board,remaining,piece},rotation,column),next,lines,accepted,
    exact_play(board,remaining,piece,rotation,column,packed))

def lines_transfer(+outcome: G.Outcome, +next: G.State, +lines: Nat,
  accepted: {outcome == G.Played{next,lines} : G.Outcome}, bounded: S.LinesBound(outcome)) -> {Nat.is_le(lines,4n) == True{} : Bool}:
  match next:
    case G.State{board,remaining}:
      %accepted : S.LinesBound(_)
      bounded

# The two endpoint bounds, exact pre-clear height, pre-clear growth, line budget.
def PlayFacts(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat) -> Type:
  {Nat.is_le(R.board_height(S.state_board(next)),Nat.add(R.board_height(board),4n)) == True{} : Bool} &
  {Nat.is_le(R.board_height(board),Nat.add(R.board_height(S.state_board(next)),4n)) == True{} : Bool} &
  {R.board_height(G.merge(board,G.shape(piece,rotation),column)) == Nat.add(R.board_height(S.state_board(next)),lines) : Nat} &
  {Nat.is_le(R.board_height(G.merge(board,G.shape(piece,rotation),column)),Nat.add(R.board_height(board),4n)) == True{} : Bool} &
  {Nat.is_le(lines,4n) == True{} : Bool}

def combine_play(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  bounds: {Nat.is_le(R.board_height(board),Nat.add(R.board_height(S.state_board(next)),lines)) == True{} : Bool} &
    {Nat.is_le(Nat.add(R.board_height(S.state_board(next)),lines),Nat.add(R.board_height(board),4n)) == True{} : Bool},
  +exact: {R.board_height(G.merge(board,G.shape(piece,rotation),column)) == Nat.add(R.board_height(S.state_board(next)),lines) : Nat},
  +line_bound: {Nat.is_le(lines,4n) == True{} : Bool}) -> PlayFacts(board,piece,rotation,column,next,lines):
  match bounds:
    case (lower,+upper):
      (A.le_trans(R.board_height(S.state_board(next)),Nat.add(R.board_height(S.state_board(next)),lines),Nat.add(R.board_height(board),4n),
         HistoryArithmetic.le_add(R.board_height(S.state_board(next)),lines),upper),
       A.le_trans(R.board_height(board),Nat.add(R.board_height(S.state_board(next)),lines),Nat.add(R.board_height(S.state_board(next)),4n),
         lower,N.add_left(R.board_height(S.state_board(next)),lines,4n,line_bound)),
       exact,
       A.le_left(Nat.add(R.board_height(S.state_board(next)),lines),R.board_height(G.merge(board,G.shape(piece,rotation),column)),Nat.add(R.board_height(board),4n),
         Equal.sym(Nat,R.board_height(G.merge(board,G.shape(piece,rotation),column)),Nat.add(R.board_height(S.state_board(next)),lines),exact),upper),line_bound)

def play_facts(+board: G.Board, +remaining: U32, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  +packed: {O.packed(board) == True{} : Bool}, +accepted: {G.play(G.Turn{board,remaining,piece},rotation,column) == G.Played{next,lines} : G.Outcome}) ->
  PlayFacts(board,piece,rotation,column,next,lines):
  combine_play(board,piece,rotation,column,next,lines,Height.successful(board,remaining,piece,rotation,column,next,lines,packed,accepted),
    successful_merge(board,remaining,piece,rotation,column,next,lines,packed,accepted),
    lines_transfer(G.play(G.Turn{board,remaining,piece},rotation,column),next,lines,accepted,Clearing.play_bound(G.Turn{board,remaining,piece},rotation,column)))

def on_draw(+board: G.Board, +piece: G.Piece, +drawn: Maybe<&2,G.Turn>, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  packed: {O.packed(board) == True{} : Bool}, effect: S.DrawEffect(board,piece,drawn),
  accepted: {S.play_draw(drawn,rotation,column) == G.Played{next,lines} : G.Outcome}) -> PlayFacts(board,piece,rotation,column,next,lines):
  match drawn:
    case None{}:
      Empty.absurd(PlayFacts(board,piece,rotation,column,next,lines),A.false_true(Equal.cong(G.Outcome,Bool,value => GameHistory.played(value),G.Invalid{},G.Played{next,lines},accepted)))
    case Some{G.Turn{+actual,+remaining,+current}}:
      match effect:
        case (+same,current_same,removed):
          +actual_packed = Equal.trans(Bool,O.packed(actual),O.packed(board),True{},Equal.cong(G.Board,Bool,value => O.packed(value),actual,board,same),packed)
          %same : PlayFacts(_,piece,rotation,column,next,lines)
          %current_same : PlayFacts(actual,_,rotation,column,next,lines)
          play_facts(actual,remaining,current,rotation,column,next,lines,actual_packed,accepted)

def step(+start: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  packed: {O.packed(S.state_board(start)) == True{} : Bool},
  accepted: {S.play_draw(G.draw(start,piece),rotation,column) == G.Played{next,lines} : G.Outcome}) ->
  PlayFacts(S.state_board(start),piece,rotation,column,next,lines):
  match start:
    case G.State{+board,+remaining}:
      on_draw(board,piece,G.draw(G.State{board,remaining},piece),rotation,column,next,lines,packed,Bag.draw_effect(board,remaining,piece),accepted)

def EndpointBounds(+start: G.State, +end: G.State, +steps: Nat) -> Type:
  {Nat.is_le(R.board_height(S.state_board(end)),Nat.add(R.board_height(S.state_board(start)),Nat.mul(4n,steps))) == True{} : Bool} &
  {Nat.is_le(R.board_height(S.state_board(start)),Nat.add(R.board_height(S.state_board(end)),Nat.mul(4n,steps))) == True{} : Bool}

def endpoints_only(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  facts: PlayFacts(board,piece,rotation,column,next,lines)) ->
  {Nat.is_le(R.board_height(S.state_board(next)),Nat.add(R.board_height(board),4n)) == True{} : Bool} &
  {Nat.is_le(R.board_height(board),Nat.add(R.board_height(S.state_board(next)),4n)) == True{} : Bool}:
  match facts:
    case (forward,reverse,exact,upper,line_bound): (forward,reverse)

def step_bounds(+start: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  packed: {O.packed(S.state_board(start)) == True{} : Bool},
  accepted: {S.play_draw(G.draw(start,piece),rotation,column) == G.Played{next,lines} : G.Outcome}) -> EndpointBounds(start,next,1n):
  endpoints_only(S.state_board(start),piece,rotation,column,next,lines,step(start,piece,rotation,column,next,lines,packed,accepted))

def add_growth(+a: Nat, +b: Nat, +c: Nat, +left: Nat, +right: Nat,
  ab: {Nat.is_le(b,Nat.add(a,left)) == True{} : Bool}, bc: {Nat.is_le(c,Nat.add(b,right)) == True{} : Bool}) ->
  {Nat.is_le(c,Nat.add(a,Nat.add(left,right))) == True{} : Bool}:
  %A.add_assoc(a,left,right) : {Nat.is_le(c,_) == True{} : Bool}
  A.le_trans(c,Nat.add(b,right),Nat.add(Nat.add(a,left),right),bc,N.add_right(b,Nat.add(a,left),right,ab))

def reverse_budget(+steps: Nat) -> {Nat.mul(4n,1n+steps) == Nat.add(Nat.mul(4n,steps),4n) : Nat}:
  Equal.trans(Nat,Nat.mul(4n,1n+steps),Nat.add(4n,Nat.mul(4n,steps)),Nat.add(Nat.mul(4n,steps),4n),Capacity.mul_succ(4n,steps),A.add_comm(4n,Nat.mul(4n,steps)))

def forward_accumulate(+a: Nat, +b: Nat, +c: Nat, +steps: Nat,
  step: {Nat.is_le(b,Nat.add(a,4n)) == True{} : Bool}, rest: {Nat.is_le(c,Nat.add(b,Nat.mul(4n,steps))) == True{} : Bool}) ->
  {Nat.is_le(c,Nat.add(a,Nat.mul(4n,1n+steps))) == True{} : Bool}:
  %Equal.sym(Nat,Nat.mul(4n,1n+steps),Nat.add(4n,Nat.mul(4n,steps)),Capacity.mul_succ(4n,steps)) :
    {Nat.is_le(c,Nat.add(a,_)) == True{} : Bool}
  add_growth(a,b,c,4n,Nat.mul(4n,steps),step,rest)

def reverse_accumulate(+a: Nat, +b: Nat, +c: Nat, +steps: Nat,
  step: {Nat.is_le(a,Nat.add(b,4n)) == True{} : Bool}, rest: {Nat.is_le(b,Nat.add(c,Nat.mul(4n,steps))) == True{} : Bool}) ->
  {Nat.is_le(a,Nat.add(c,Nat.mul(4n,1n+steps))) == True{} : Bool}:
  %Equal.sym(Nat,Nat.mul(4n,1n+steps),Nat.add(Nat.mul(4n,steps),4n),reverse_budget(steps)) :
    {Nat.is_le(a,Nat.add(c,_)) == True{} : Bool}
  add_growth(c,b,a,Nat.mul(4n,steps),4n,rest,step)

def combine_bounds(+start: G.State, +next: G.State, +end: G.State, +steps: Nat,
  first: EndpointBounds(start,next,1n), rest: EndpointBounds(next,end,steps)) -> EndpointBounds(start,end,1n+steps):
  match first:
    case (sf,sr):
      match rest:
        case (rf,rr):
          (forward_accumulate(R.board_height(S.state_board(start)),R.board_height(S.state_board(next)),R.board_height(S.state_board(end)),steps,sf,rf),
           reverse_accumulate(R.board_height(S.state_board(start)),R.board_height(S.state_board(next)),R.board_height(S.state_board(end)),steps,sr,rr))

# State validity is threaded once; only its Data-valued liveness proof is copied.
def Summary(+start: G.State, +end: G.State, +steps: Nat) -> Type:
  S.StateValid(end) & {O.packed(S.state_board(end)) == True{} : Bool} &
  {G.is_lost(S.state_board(end)) == False{} : Bool} & EndpointBounds(start,end,steps)

def base_summary(+start: G.State, valid: S.StateValid(start), packed: {O.packed(S.state_board(start)) == True{} : Bool}) -> Summary(start,start,0n):
  match start:
    case G.State{+board,remaining}:
      (board_valid,bag) = valid
      (normal,live_once) = board_valid
      +live = {live_once : {G.is_lost(board) == False{} : Bool}}
      (((normal,live),bag),packed,live,HistoryArithmetic.le_add(R.board_height(board),0n),HistoryArithmetic.le_add(R.board_height(board),0n))

def combine_summary(+start: G.State, +next: G.State, +end: G.State, +steps: Nat,
  first: EndpointBounds(start,next,1n), child: Summary(next,end,steps)) -> Summary(start,end,1n+steps):
  match child:
    case (valid,packed,live,forward,reverse):
      (valid,packed,live,combine_bounds(start,next,end,steps,first,(forward,reverse)))

def summary(+records: +List<H.PlayRecord>, +start: G.State, +end: G.State,
  valid: S.StateValid(start), +packed: {O.packed(S.state_board(start)) == True{} : Bool}, history: H.GameHistory(records,start,end)) ->
  Summary(start,end,H.plays(records)):
  match records:
    case Nil{}:
      %history : Summary(start,_,0n)
      base_summary(start,valid,packed)
    case Con{H.PlayRecord{+piece,+rotation,+column,+next,+lines},+tail}:
      (+accepted,rest) = history
      combine_summary(start,next,end,H.plays(tail),step_bounds(start,piece,rotation,column,next,lines,packed,accepted),
        summary(tail,next,end,StateHistory.step(start,piece,rotation,column,next,lines,valid,accepted),
          Packed.step(start,piece,rotation,column,next,lines,packed,accepted),rest))

def bounds_only(+start: G.State, +end: G.State, +steps: Nat, result: Summary(start,end,steps)) -> EndpointBounds(start,end,steps):
  match result:
    case (valid,packed,live,forward,reverse): (forward,reverse)

def history_bounds(+records: +List<H.PlayRecord>, +start: G.State, +end: G.State,
  valid: S.StateValid(start), packed: {O.packed(S.state_board(start)) == True{} : Bool}, history: H.GameHistory(records,start,end)) ->
  EndpointBounds(start,end,H.plays(records)):
  bounds_only(start,end,H.plays(records),summary(records,start,end,valid,packed,history))

def live_height(+board: G.Board, live: {G.is_lost(board) == False{} : Bool}) -> {Nat.is_le(R.board_height(board),20n) == True{} : Bool}:
  match board:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      A.le_left(G.height(O.rows(G.Board{a,b,c,d,e,f,g,h,i,j})),R.board_height(G.Board{a,b,c,d,e,f,g,h,i,j}),20n,
        Height.exact(G.Board{a,b,c,d,e,f,g,h,i,j}),Limits.from_above(O.rows(G.Board{a,b,c,d,e,f,g,h,i,j}),live))

def cap_endpoint(+from: Nat, +to: Nat, +cap: Nat, +steps: Nat,
  bound: {Nat.is_le(to,Nat.add(from,Nat.mul(4n,steps))) == True{} : Bool}, capped: {Nat.is_le(from,cap) == True{} : Bool}) ->
  {Nat.is_le(to,Nat.add(cap,Nat.mul(4n,steps))) == True{} : Bool}:
  A.le_trans(to,Nat.add(from,Nat.mul(4n,steps)),Nat.add(cap,Nat.mul(4n,steps)),bound,N.add_right(from,cap,Nat.mul(4n,steps),capped))

def parent_after_suffix(+start: G.State, +middle: G.State, +end: G.State, +used: Nat, +remaining: Nat, +start_cap: Nat, +end_cap: Nat,
  live: {G.is_lost(S.state_board(middle)) == False{} : Bool},
  forward: {Nat.is_le(R.board_height(S.state_board(middle)),Nat.add(R.board_height(S.state_board(start)),Nat.mul(4n,used))) == True{} : Bool},
  result: Summary(middle,end,remaining),
  start_bound: {Nat.is_le(R.board_height(S.state_board(start)),start_cap) == True{} : Bool},
  end_bound: {Nat.is_le(R.board_height(S.state_board(end)),end_cap) == True{} : Bool}) ->
  {Nat.is_le(R.board_height(S.state_board(middle)),E.parent(start_cap,end_cap,used,remaining)) == True{} : Bool}:
  match result:
    case (valid,packed,end_live,sf,sr):
      +height = R.board_height(S.state_board(middle))
      +front = Nat.add(start_cap,Nat.mul(4n,used))
      +back = Nat.add(end_cap,Nat.mul(4n,remaining))
      minimum_lower(height,20n,E.minimum(front,back),live_height(S.state_board(middle),live),
        minimum_lower(height,front,back,
          cap_endpoint(R.board_height(S.state_board(start)),height,start_cap,used,forward,start_bound),
          cap_endpoint(R.board_height(S.state_board(end)),height,end_cap,remaining,sr,end_bound)))

def parent_after_prefix(+suffix: +List<H.PlayRecord>, +start: G.State, +middle: G.State, +end: G.State, +used: Nat, +start_cap: Nat, +end_cap: Nat,
  result: Summary(start,middle,used), last: H.GameHistory(suffix,middle,end),
  start_bound: {Nat.is_le(R.board_height(S.state_board(start)),start_cap) == True{} : Bool},
  end_bound: {Nat.is_le(R.board_height(S.state_board(end)),end_cap) == True{} : Bool}) ->
  {Nat.is_le(R.board_height(S.state_board(middle)),E.parent(start_cap,end_cap,used,H.plays(suffix))) == True{} : Bool}:
  match result:
    case (valid,packed,live,forward,reverse):
      parent_after_suffix(start,middle,end,used,H.plays(suffix),start_cap,end_cap,live,forward,summary(suffix,middle,end,valid,packed,last),start_bound,end_bound)

def parent(+prefix: +List<H.PlayRecord>, +suffix: +List<H.PlayRecord>, +start: G.State, +middle: G.State, +end: G.State, +start_cap: Nat, +end_cap: Nat,
  valid: S.StateValid(start), packed: {O.packed(S.state_board(start)) == True{} : Bool},
  first: H.GameHistory(prefix,start,middle), last: H.GameHistory(suffix,middle,end),
  start_bound: {Nat.is_le(R.board_height(S.state_board(start)),start_cap) == True{} : Bool},
  end_bound: {Nat.is_le(R.board_height(S.state_board(end)),end_cap) == True{} : Bool}) ->
  {Nat.is_le(R.board_height(S.state_board(middle)),E.parent(start_cap,end_cap,H.plays(prefix),H.plays(suffix))) == True{} : Bool}:
  parent_after_prefix(suffix,start,middle,end,H.plays(prefix),start_cap,end_cap,summary(prefix,start,middle,valid,packed,first),last,start_bound,end_bound)

def merged_to_next(+merged: Nat, +after: Nat, +lines: Nat,
  exact: {merged == Nat.add(after,lines) : Nat}, bounded: {Nat.is_le(lines,4n) == True{} : Bool}) ->
  {Nat.is_le(merged,Nat.add(after,4n)) == True{} : Bool}:
  A.le_left(Nat.add(after,lines),merged,Nat.add(after,4n),Equal.sym(Nat,merged,Nat.add(after,lines),exact),N.add_left(after,lines,4n,bounded))

def temporary_after_step(+start: G.State, +middle: G.State, +next: G.State, +end: G.State,
  +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +lines: Nat, +used: Nat, +tail_steps: Nat, +start_cap: Nat, +end_cap: Nat,
  live: {G.is_lost(S.state_board(middle)) == False{} : Bool},
  forward: {Nat.is_le(R.board_height(S.state_board(middle)),Nat.add(R.board_height(S.state_board(start)),Nat.mul(4n,used))) == True{} : Bool},
  facts: PlayFacts(S.state_board(middle),piece,rotation,column,next,lines), result: Summary(next,end,tail_steps),
  start_bound: {Nat.is_le(R.board_height(S.state_board(start)),start_cap) == True{} : Bool},
  end_bound: {Nat.is_le(R.board_height(S.state_board(end)),end_cap) == True{} : Bool}) ->
  {Nat.is_le(R.board_height(G.merge(S.state_board(middle),G.shape(piece,rotation),column)),E.temporary(start_cap,end_cap,used,1n+tail_steps)) == True{} : Bool}:
  match facts:
    case (nf,nr,exact,+upper,line_bound):
      match result:
        case (valid,packed,end_live,sf,sr):
          +height = R.board_height(G.merge(S.state_board(middle),G.shape(piece,rotation),column))
          +middle_height = R.board_height(S.state_board(middle))
          +next_height = R.board_height(S.state_board(next))
          +start_height = R.board_height(S.state_board(start))
          +end_height = R.board_height(S.state_board(end))
          +front = Nat.add(start_cap,Nat.mul(4n,1n+used))
          +back = Nat.add(end_cap,Nat.mul(4n,1n+tail_steps))
          minimum_lower(height,24n,E.minimum(front,back),
            A.le_trans(height,Nat.add(middle_height,4n),24n,upper,N.add_right(middle_height,20n,4n,live_height(S.state_board(middle),live))),
            minimum_lower(height,front,back,
              cap_endpoint(start_height,height,start_cap,1n+used,reverse_accumulate(height,middle_height,start_height,used,upper,forward),start_bound),
              cap_endpoint(end_height,height,end_cap,1n+tail_steps,
                reverse_accumulate(height,next_height,end_height,tail_steps,merged_to_next(height,next_height,lines,exact,line_bound),sr),end_bound)))

def temporary_after_prefix(+suffix: +List<H.PlayRecord>, +start: G.State, +middle: G.State, +next: G.State, +end: G.State,
  +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +lines: Nat, +used: Nat, +start_cap: Nat, +end_cap: Nat,
  result: Summary(start,middle,used), +accepted: {S.play_draw(G.draw(middle,piece),rotation,column) == G.Played{next,lines} : G.Outcome},
  last: H.GameHistory(suffix,next,end),
  start_bound: {Nat.is_le(R.board_height(S.state_board(start)),start_cap) == True{} : Bool},
  end_bound: {Nat.is_le(R.board_height(S.state_board(end)),end_cap) == True{} : Bool}) ->
  {Nat.is_le(R.board_height(G.merge(S.state_board(middle),G.shape(piece,rotation),column)),E.temporary(start_cap,end_cap,used,1n+H.plays(suffix))) == True{} : Bool}:
  match result:
    case (valid,+packed,live,forward,reverse):
      temporary_after_step(start,middle,next,end,piece,rotation,column,lines,used,H.plays(suffix),start_cap,end_cap,live,forward,
        step(middle,piece,rotation,column,next,lines,packed,accepted),
        summary(suffix,next,end,StateHistory.step(middle,piece,rotation,column,next,lines,valid,accepted),
          Packed.step(middle,piece,rotation,column,next,lines,packed,accepted),last),start_bound,end_bound)

def temporary(+prefix: +List<H.PlayRecord>, +suffix: +List<H.PlayRecord>, +start: G.State, +middle: G.State, +next: G.State, +end: G.State,
  +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +lines: Nat, +start_cap: Nat, +end_cap: Nat,
  valid: S.StateValid(start), packed: {O.packed(S.state_board(start)) == True{} : Bool}, first: H.GameHistory(prefix,start,middle),
  accepted: {S.play_draw(G.draw(middle,piece),rotation,column) == G.Played{next,lines} : G.Outcome}, last: H.GameHistory(suffix,next,end),
  start_bound: {Nat.is_le(R.board_height(S.state_board(start)),start_cap) == True{} : Bool},
  end_bound: {Nat.is_le(R.board_height(S.state_board(end)),end_cap) == True{} : Bool}) ->
  {Nat.is_le(R.board_height(G.merge(S.state_board(middle),G.shape(piece,rotation),column)),E.temporary(start_cap,end_cap,H.plays(prefix),1n+H.plays(suffix))) == True{} : Bool}:
  temporary_after_prefix(suffix,start,middle,next,end,piece,rotation,column,lines,H.plays(prefix),start_cap,end_cap,summary(prefix,start,middle,valid,packed,first),accepted,last,start_bound,end_bound)
