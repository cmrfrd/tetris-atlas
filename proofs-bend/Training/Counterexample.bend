# Search legal draw orders against one frozen actor, then replay the witness.
import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Tetris/Predecessor.bend as Moves
import ./Actor.bend as Actor
import ./BoardEnvelope.bend as Envelope
import ./Model.bend as Model
import ./ProbeScreen.bend as Screen
import ./Reward.bend as Reward
import ./Search.bend as Search
import ./Train.bend as Train

type Decision is Data:
  Stopped{}
  Unknown{}
  Played{move: Policy.AtlasMove, next: Game.State, seed: U32}

type Trial is Type:
  Trial{eval: Search.Evaluation, decision: Decision}

type Attack is Data:
  TopOut{pieces: +List<Game.Piece>}
  Capped{pieces: +List<Game.Piece>}
  Incomplete{}

type Mine is Type:
  Mine{eval: Search.Evaluation, attack: Attack}

type Pick is Data:
  Dead{piece: Game.Piece}
  Risk{piece: Game.Piece, state: Game.State, seed: U32, cost: Nat}
  Missing{}

type Scan is Type:
  Scan{eval: Search.Evaluation, pick: Pick}

def trial_played(move: Policy.AtlasMove, seed: U32, eval: Search.Evaluation, outcome: Game.Outcome) -> Trial:
  match outcome:
    case Game.Played{state,lines}: Trial{eval,Played{move,state,seed}}
    case _: Trial{eval,Unknown{}}

def trial_result(mode: Actor.PolicyMode, turn: Game.Turn, result: Search.SearchResult) -> Trial:
  match result:
    case Search.SearchResult{eval,seed,Some{+move},value,visits,True{}}:
      trial_played(move,seed,eval,Envelope.play(Actor.limits(mode),turn,move))
    case Search.SearchResult{eval,seed,None{},value,visits,True{}}: Trial{eval,Stopped{}}
    case Search.SearchResult{eval,seed,choice,value,visits,False{}}: Trial{eval,Unknown{}}

def choose(+mode: Actor.PolicyMode, +turn: Game.Turn, eval: Search.Evaluation, seed: U32) -> Trial:
  trial_result(mode,turn,Actor.choose(mode,turn,eval,seed))

def add_pressure(cost: Nat, risk: Reward.BoardRisk) -> Nat:
  Reward.BoardRisk{height,holes} = risk
  Nat.add(cost,Nat.add(Nat.mul(8n,height),Nat.mul(4n,holes)))

def pressure(state: Game.State) -> Nat:
  Game.State{+board,bag} = state
  add_pressure(Search.board_cost(board),Reward.board_risk(board))

def higher(risk: Bool, proposal: Pick, previous: Pick) -> Pick:
  match risk:
    case True{}: proposal
    case False{}: previous

def riskier(piece: Game.Piece, state: Game.State, seed: U32, +cost: Nat, previous: Pick) -> Pick:
  match previous:
    case Risk{old,after,rng,+prior}:
      higher(Nat.is_lt(prior,cost),Risk{piece,state,seed,cost},Risk{old,after,rng,prior})
    case Missing{}: Risk{piece,state,seed,cost}
    case Dead{loser}: Dead{loser}

def compare(piece: Game.Piece, previous: Pick, result: Trial) -> Scan:
  match result:
    case Trial{eval,Stopped{}}: Scan{eval,Dead{piece}}
    case Trial{eval,Unknown{}}: Scan{eval,previous}
    case Trial{eval,Played{move,+state,seed}}: Scan{eval,riskier(piece,state,seed,pressure(state),previous)}

def scan(turns: +List<Game.Turn>, +mode: Actor.PolicyMode, +seed: U32, current: Scan) -> Scan:
  match turns current:
    case Nil{} done: done
    case _ Scan{eval,Dead{piece}}: Scan{eval,Dead{piece}}
    case Con{Game.Turn{board,bag,+piece},rest} Scan{eval,pick}:
      scan(rest,mode,seed,compare(piece,pick,choose(mode,Game.Turn{board,bag,piece},eval,seed)))

def scan_order(+turns: +List<Game.Turn>, seed: U32) -> +List<Game.Turn>:
  +count = List.length(&2,Game.Turn,turns)
  +start = U32.to_nat(U32.mod(U32.shrn(seed,8n),U32.from_nat(Nat.max(1n,count))))
  List.append(&2,Game.Turn,List.drop(&2,Game.Turn,turns,start),List.take(&2,Game.Turn,turns,start))

def scan_shortlist(schedule: Screen.Schedule, mode: Actor.PolicyMode, seed: U32, eval: Search.Evaluation) -> Scan:
  match schedule:
    case Screen.Terminal{piece}: Scan{eval,Dead{piece}}
    case Screen.Shortlist{turns}: scan(turns,mode,seed,Scan{eval,Missing{}})

def scan_draws(width: Nat, turns: +List<Game.Turn>, mode: Actor.PolicyMode, +seed: U32, eval: Search.Evaluation) -> Scan:
  match width:
    case 0n: scan(scan_order(turns,seed),mode,seed,Scan{eval,Missing{}})
    case 1n+p: scan_shortlist(Screen.rank(1n+p,scan_order(turns,seed),[]),mode,seed,eval)

def mine_from(fuel: Nat, +width: Nat, +mode: Actor.PolicyMode, +prefix: +List<Game.Piece>, current: Scan) -> Mine:
  match fuel current:
    case _ Scan{eval,Dead{piece}}: Mine{eval,TopOut{List.reverse(&2,Game.Piece,Con{piece,prefix})}}
    case _ Scan{eval,Missing{}}: Mine{eval,Incomplete{}}
    case 0n Scan{eval,Risk{piece,state,seed,cost}}: Mine{eval,Capped{List.reverse(&2,Game.Piece,Con{piece,prefix})}}
    case 1n+p Scan{eval,Risk{piece,state,+seed,cost}}:
      turns = Search.legal_draws(Game.pieces(),state)
      mine_from(p,width,mode,Con{piece,prefix},scan_draws(width,turns,mode,seed,eval))

def mine(fuel: Nat, +width: Nat, +mode: Actor.PolicyMode, +seed: U32, eval: Search.Evaluation) -> Mine:
  match fuel:
    case 0n: Mine{eval,Capped{[]}}
    case 1n+p:
      turns = Search.legal_draws(Game.pieces(),Game.init())
      mine_from(p,width,mode,[],scan_draws(width,turns,mode,seed,eval))

type Frame is Data:
  Frame{turn: Game.Turn, original: Policy.AtlasMove, seed_after: U32, reward: F32}

type ReplayEnd is Data:
  Survived{state: Game.State, seed: U32}
  Failed{last: Game.Turn}
  Invalid{}

type Replay is Type:
  Replay{eval: Search.Evaluation, result: ReplayEnd, frames: +List<Frame>}

def placed_frame(turn: Game.Turn, move: Policy.AtlasMove, after: U32, state: Game.State) -> Frame:
  Frame{turn,move,after,Reward.placement(Reward.Quality{},state)}

def replay_decision(+turn: Game.Turn, frames: +List<Frame>, trial: Trial,
  next: Game.State -> U32 -> Search.Evaluation -> +List<Frame> -> Replay) -> Replay:
  match trial:
    case Trial{eval,Unknown{}}: Replay{eval,Invalid{},frames}
    case Trial{eval,Stopped{}}: Replay{eval,Failed{turn},frames}
    case Trial{eval,Played{move,+state,+seed}}:
      next(state,seed,eval,Con{placed_frame(turn,move,seed,state),frames})

def replay_step(drawn: Maybe<&2,Game.Turn>, mode: Actor.PolicyMode, eval: Search.Evaluation, +seed: U32,
  frames: +List<Frame>, next: Game.State -> U32 -> Search.Evaluation -> +List<Frame> -> Replay) -> Replay:
  match drawn:
    case None{}: Replay{eval,Invalid{},frames}
    case Some{+turn}:
      applied = choose(mode,turn,eval,seed)
      replay_decision(turn,frames,applied,next)


def replay(pieces: +List<Game.Piece>, +mode: Actor.PolicyMode, state: Game.State, +seed: U32,
  eval: Search.Evaluation, frames: +List<Frame>) -> Replay:
  match pieces:
    case Nil{}: Replay{eval,Survived{state,seed},frames}
    case Con{piece,rest}:
      replay_step(Game.draw(state,piece),mode,eval,seed,frames,
        after => rng => scorer => trail => replay(rest,mode,after,rng,scorer,trail))

def random_step(drawn: Search.Draw, mode: Actor.PolicyMode, +seed: U32, eval: Search.Evaluation,
  frames: +List<Frame>, next: Game.State -> U32 -> U32 -> Search.Evaluation -> +List<Frame> -> Replay) -> Replay:
  match drawn:
    case Search.NoDraw{rng}: Replay{eval,Invalid{},frames}
    case Search.Draw{+turn,rng}:
      replay_decision(turn,frames,choose(mode,turn,eval,seed),
        state => after => scorer => trail => next(state,rng,after,scorer,trail))

# Generate a legal continuation with an independent draw stream.
def random_tail(fuel: Nat, +mode: Actor.PolicyMode, state: Game.State, +draw_seed: U32, +seed: U32,
  eval: Search.Evaluation, frames: +List<Frame>) -> Replay:
  match fuel:
    case 0n: Replay{eval,Survived{state,seed},frames}
    case 1n+p:
      random_step(Search.sample_draw(state,draw_seed),mode,seed,eval,frames,
        next => bag_rng => rng => scorer => trail => random_tail(p,mode,next,bag_rng,rng,scorer,trail))

def frame_samples(frames: +List<Frame>) -> +List<Train.Sample>:
  match frames:
    case Nil{}: []
    case Con{Frame{turn,move,after,reward},rest}: Con{Train.Sample{turn,reward},frame_samples(rest)}

type Repair is Data:
  Repaired{distance: Nat, move: Policy.AtlasMove, samples: +List<Train.Sample>}
  Unrepaired{}

type RepairResult is Type:
  RepairResult{eval: Search.Evaluation, repair: Repair}

def verified_repair(result: Replay, distance: Nat, move: Policy.AtlasMove,
  fixed: +List<Frame>, losing: +List<Train.Sample>, next: Search.Evaluation -> RepairResult) -> RepairResult:
  match result:
    case Replay{eval,Survived{state,seed},fresh}:
      recovered = Actor.observed_returns(frame_samples(fixed),0.0,[])
      alternative = Actor.observed_returns(frame_samples(fresh),0.0,[])
      negative = Actor.observed_returns(losing,0.0,[])
      samples = List.append(&2,Train.Sample,negative,List.append(&2,Train.Sample,recovered,alternative))
      RepairResult{eval,Repaired{distance,move,samples}}
    case Replay{eval,_,frames}: next(eval)

def verify_fresh(fixed: Replay, mode: Actor.PolicyMode, start: Game.State, seed: U32, draw_seed: U32,
  +distance: Nat, move: Policy.AtlasMove, losing: +List<Train.Sample>,
  next: Search.Evaluation -> RepairResult) -> RepairResult:
  match fixed:
    case Replay{eval,Survived{state,rng},frames}:
      fresh = random_tail(Nat.add(distance,7n),mode,start,U32.xor(draw_seed,2654435769),seed,eval,[])
      verified_repair(fresh,distance,move,frames,losing,next)
    case Replay{eval,_,frames}: next(eval)

def extend_fixed(result: Replay, mode: Actor.PolicyMode, draw_seed: U32) -> Replay:
  match result:
    case Replay{eval,Survived{state,seed},frames}: random_tail(7n,mode,state,draw_seed,seed,eval,frames)
    case other: other

def verify_move(+start: Game.State, move: Policy.AtlasMove, +mode: Actor.PolicyMode, +seed: U32, +draw_seed: U32,
  suffix: +List<Game.Piece>, distance: Nat, losing: +List<Train.Sample>, eval: Search.Evaluation,
  next: Search.Evaluation -> RepairResult) -> RepairResult:
  exact = replay(suffix,mode,start,seed,eval,[])
  verify_fresh(extend_fixed(exact,mode,draw_seed),mode,start,seed,draw_seed,distance,move,losing,next)

def rotation(rotation: Game.Rotation) -> Nat:
  match rotation:
    case Game.R0{}: 0n
    case Game.R90{}: 1n
    case Game.R180{}: 2n
    case Game.R270{}: 3n

def same_move(a: Policy.AtlasMove, b: Policy.AtlasMove) -> Bool:
  Policy.AtlasMove{r,c} = a
  Policy.AtlasMove{s,d} = b
  Bool.and(Nat.is_eq(rotation(r),rotation(s)),Nat.is_eq(c,d))

type Alternative is Data:
  Alternative{move: Policy.AtlasMove, next: Game.State, cost: Nat}

def cheaper(left: Alternative, right: Alternative) -> Bool:
  Alternative{move,a,x} = left
  Alternative{other,b,y} = right
  Nat.is_le(x,y)

def collect_alternative(original: Bool, alternative: Alternative, rest: +List<Alternative>) -> +List<Alternative>:
  match original:
    case True{}: rest
    case False{}: Con{alternative,rest}

def collect(edges: +List<Search.Edge>, +original: Policy.AtlasMove) -> +List<Alternative>:
  match edges:
    case Nil{}: []
    case Con{Search.Edge{+move,+state,lines,visits,total,draws,prior,reward},rest}:
      collect_alternative(same_move(move,original),Alternative{move,state,pressure(state)},collect(rest,original))

def alternatives(edges: +List<Alternative>, +mode: Actor.PolicyMode, +seed: U32, +draw_seed: U32,
  +suffix: +List<Game.Piece>, +distance: Nat, +losing: +List<Train.Sample>, eval: Search.Evaluation) -> RepairResult:
  match edges:
    case Nil{}: RepairResult{eval,Unrepaired{}}
    case Con{Alternative{move,state,cost},rest}:
      verify_move(state,move,mode,seed,draw_seed,suffix,distance,losing,eval,
        scorer => alternatives(rest,mode,seed,draw_seed,suffix,distance,losing,scorer))

def rewind_next(result: RepairResult, next: Search.Evaluation -> RepairResult) -> RepairResult:
  match result:
    case RepairResult{eval,Unrepaired{}}: next(eval)
    case hit: hit

def rewind(fuel: Nat, frames: +List<Frame>, +mode: Actor.PolicyMode, +draw_seed: U32, +distance: Nat,
  +suffix: +List<Game.Piece>, +losing: +List<Train.Sample>, eval: Search.Evaluation) -> RepairResult:
  match fuel frames:
    case 0n _: RepairResult{eval,Unrepaired{}}
    case _ Nil{}: RepairResult{eval,Unrepaired{}}
    case 1n+p Con{Frame{Game.Turn{board,bag,+piece},original,after,reward},rest}:
      +turn : Game.Turn = Game.Turn{board,bag,piece}
      edges = Search.candidates_with(Actor.limits(mode),turn,Moves.actions(piece))
      ranked = List.take(&2,Alternative,List.sort(Alternative,cheaper,collect(edges,original)),8n)
      result = alternatives(ranked,mode,after,draw_seed,suffix,distance,losing,eval)
      rewind_next(result,scorer => rewind(p,rest,mode,draw_seed,1n+distance,Con{piece,suffix},
        List.append(&2,Train.Sample,losing,[Train.Sample{turn,reward}]),scorer))

type Finding is Data:
  Finding{attack: Attack, repair: Repair, replayed: Bool}

type Challenge is Type:
  Challenge{eval: Search.Evaluation, finding: Finding}

def finish_repair(repaired: RepairResult, path: +List<Game.Piece>) -> Challenge:
  RepairResult{eval,repair} = repaired
  Challenge{eval,Finding{TopOut{path},repair,True{}}}

def confirm_exact(matches: Bool, +pieces: +List<Game.Piece>, +turn: Game.Turn, frames: +List<Frame>,
  mode: Actor.PolicyMode, seed: U32, eval: Search.Evaluation) -> Challenge:
  match matches:
    case False{}: Challenge{eval,Finding{TopOut{pieces},Unrepaired{},False{}}}
    case True{}:
      Game.Turn{board,bag,piece} = turn
      finish_repair(rewind(14n,frames,mode,seed,1n,[piece],[Train.Sample{turn,0.0}],eval),pieces)

def confirm(result: Replay, +pieces: +List<Game.Piece>, mode: Actor.PolicyMode, seed: U32) -> Challenge:
  match result:
    case Replay{eval,Failed{turn},+frames}:
      matches = Nat.is_eq(List.length(&2,Game.Piece,pieces),1n+List.length(&2,Frame,frames))
      confirm_exact(matches,pieces,turn,frames,mode,seed,eval)
    case Replay{eval,_,frames}: Challenge{eval,Finding{TopOut{pieces},Unrepaired{},False{}}}

def investigate(mine_result: Mine, +mode: Actor.PolicyMode, +seed: U32) -> Challenge:
  match mine_result:
    case Mine{eval,TopOut{+pieces}}: confirm(replay(pieces,mode,Game.init(),seed,eval,[]),pieces,mode,seed)
    case Mine{eval,other}: Challenge{eval,Finding{other,Unrepaired{},False{}}}

def search(limit: Nat, width: Nat, +mode: Actor.PolicyMode, +seed: U32, eval: Search.Evaluation) -> Challenge:
  investigate(mine(limit,width,mode,seed,eval),mode,seed)
