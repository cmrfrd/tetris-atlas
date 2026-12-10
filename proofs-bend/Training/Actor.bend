# Independent game workers. The game and search use separate random streams.
import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ./BoardEnvelope.bend as Envelope
import ./Model.bend as Model
import ./Reward.bend as Reward
import ./Search.bend as Search
import ./Train.bend as Train

type PolicyMode is Data:
  Heuristic{}
  Warmup{}
  Puct{simulations: Nat, depth: Nat}
  Guided{simulations: Nat, depth: Nat}
  Quality{simulations: Nat, depth: Nat, guidance: Search.Guidance, limits: Envelope.Limits}
  WorstCase{simulations: Nat, depth: Nat, limits: Envelope.Limits}

type End is Data:
  Horizon{}
  TopOut{}
  Unknown{}

type Episode is Data:
  Episode{seed: U32, end: End, pieces: Nat, simulations: Nat, samples: +List<Train.Sample>, quality_sum: Maybe<&2,F32>, lines_cleared: Nat}

type Statistics is Data:
  Statistics{pieces: Nat, simulations: Nat, samples: +List<Train.Sample>, quality_sum: Maybe<&2,F32>, lines_cleared: Nat}

type Streams is Data:
  Streams{draw: U32, search: U32}

def cheaper(+edge: Search.Edge, +best: Search.Edge) -> Search.Edge:
  Search.prefer_edge(edge,best,Nat.is_lt(Search.edge_cost(edge),Search.edge_cost(best)))

def cheapest(edges: +List<Search.Edge>, best: Search.Edge) -> Search.Edge:
  match edges:
    case Nil{}: best
    case Con{edge,rest}: cheapest(rest,cheaper(edge,best))

def heuristic_choice(edge: Search.Edge, eval: Search.Evaluation, seed: U32) -> Search.SearchResult:
  Search.Edge{move,state,lines,visits,total,children,prior,reward} = edge
  Search.SearchResult{eval,seed,Some{move},1.0,0n,True{}}

def heuristic(tree: Search.Tree, eval: Search.Evaluation, seed: U32) -> Search.SearchResult:
  match tree:
    case Search.Node{turn,Nil{},visits,mass}: Search.SearchResult{eval,seed,None{},0.0,0n,True{}}
    case Search.Node{turn,Con{head,rest},visits,mass}: heuristic_choice(cheapest(rest,head),eval,seed)
    case _: Search.SearchResult{eval,seed,None{},0.0,0n,False{}}

def choose(mode: PolicyMode, turn: Game.Turn, eval: Search.Evaluation, seed: U32) -> Search.SearchResult:
  match mode:
    case Heuristic{}: heuristic(Search.open(turn),eval,seed)
    case Warmup{}: heuristic(Search.open(turn),eval,seed)
    case Puct{simulations,depth}: Search.search(Search.Uniform{},simulations,depth,turn,eval,seed)
    case Guided{simulations,depth}: Search.search(Search.HeightAndHoles{},simulations,depth,turn,eval,seed)
    case Quality{simulations,depth,guidance,limits}: Search.search_with_limits(limits,guidance,simulations,depth,turn,eval,seed)
    case WorstCase{simulations,depth,limits}:
      Search.search_with_teacher(limits,Search.Dellacherie{},simulations,depth,turn,eval,seed)

def limits(mode: PolicyMode) -> Envelope.Limits:
  match mode:
    case Quality{simulations,depth,guidance,bounds}: bounds
    case WorstCase{simulations,depth,bounds}: bounds
    case _: Envelope.Unbounded{}

def finish(seed: U32, end: End, stats: Statistics) -> Episode:
  Statistics{pieces,simulations,samples,quality,lines} = stats
  Episode{seed,end,pieces,simulations,List.reverse(&2,Train.Sample,samples),quality,lines}

def record(mode: PolicyMode, turn: Game.Turn, played: F32, target: F32, samples: +List<Train.Sample>) -> +List<Train.Sample>:
  match mode:
    case Heuristic{}: samples
    case Warmup{}: Con{Train.Sample{turn,played},samples}
    case Guided{simulations,depth}: Con{Train.Sample{turn,played},samples}
    case Quality{simulations,depth,guidance,limits}: Con{Train.Sample{turn,played},samples}
    case Puct{simulations,depth}: Con{Train.Sample{turn,target},samples}
    case WorstCase{simulations,depth,limits}: Con{Train.Sample{turn,target},samples}

def played_stats(mode: PolicyMode, turn: Game.Turn, value: F32, visits: Nat, state: Game.State, lines: Nat,
  stats: Statistics) -> Statistics:
  match stats:
    case Statistics{pieces,sims,samples,None{},cleared}:
      Statistics{1n+pieces,Nat.add(sims,visits),record(mode,turn,1.0,value,samples),None{},Nat.add(cleared,lines)}
    case Statistics{pieces,sims,samples,Some{sum},cleared}:
      +quality = Reward.quality(state)
      Statistics{1n+pieces,Nat.add(sims,visits),record(mode,turn,Reward.shaped(quality),value,samples),
        Some{F32.add(sum,quality)},Nat.add(cleared,lines)}

def advance(mode: PolicyMode, seed: U32, turn: Game.Turn, value: F32, visits: Nat, outcome: Game.Outcome,
  eval: Search.Evaluation, streams: Streams, stats: Statistics,
  next: Game.State -> Search.Evaluation -> Streams -> Statistics -> Episode) -> Episode:
  match outcome:
    case Game.Played{+state,lines}:
      next(state,eval,streams,played_stats(mode,turn,value,visits,state,lines,stats))
    case _: finish(seed,Unknown{},stats)

def apply_result(+mode: PolicyMode, +seed: U32, draw_seed: U32, +turn: Game.Turn, result: Search.SearchResult,
  stats: Statistics, next: Game.State -> Search.Evaluation -> Streams -> Statistics -> Episode) -> Episode:
  match result stats:
    case Search.SearchResult{eval,rng,choice,value,visits,False{}} summary: finish(seed,Unknown{},summary)
    case Search.SearchResult{eval,rng,None{},value,visits,True{}} Statistics{pieces,sims,samples,quality,lines}:
      finish(seed,TopOut{},Statistics{pieces,Nat.add(sims,visits),record(mode,turn,0.0,0.0,samples),quality,lines})
    case Search.SearchResult{eval,rng,Some{move},value,visits,True{}} summary:
      advance(mode,seed,turn,value,visits,Envelope.play(limits(mode),turn,move),eval,Streams{draw_seed,rng},summary,next)

def step(+mode: PolicyMode, seed: U32, search_seed: U32, drawn: Search.Draw, eval: Search.Evaluation,
  stats: Statistics, next: Game.State -> Search.Evaluation -> Streams -> Statistics -> Episode) -> Episode:
  match drawn:
    case Search.NoDraw{rng}: finish(seed,Unknown{},stats)
    case Search.Draw{+turn,rng}:
      apply_result(mode,seed,rng,turn,choose(mode,turn,eval,search_seed),stats,next)

def play(remaining: Nat, +mode: PolicyMode, +seed: U32, state: Game.State, eval: Search.Evaluation,
  streams: Streams, stats: Statistics) -> Episode:
  match remaining streams:
    case 0n _: finish(seed,Horizon{},stats)
    case 1n+p Streams{draw_seed,search_seed}:
      step(mode,seed,search_seed,Search.sample_draw(state,draw_seed),eval,stats,
        next => scorer => rng => counters => play(p,mode,seed,next,scorer,rng,counters))

# A truncated episode contributes a finite observed return.
# The episode status still distinguishes a horizon cutoff from an actual loss.
def observed_returns(samples: +List<Train.Sample>, continuation: F32, result: +List<Train.Sample>) -> +List<Train.Sample>:
  match samples:
    case Nil{}: result
    case Con{Train.Sample{turn,played},rest}:
      +target = Reward.backup(played,continuation)
      observed_returns(rest,target,Con{Train.Sample{turn,target},result})

def label_returns(episode: Episode) -> Episode:
  Episode{seed,end,pieces,simulations,samples,quality,lines} = episode
  Episode{seed,end,pieces,simulations,observed_returns(List.reverse(&2,Train.Sample,samples),0.0,[]),quality,lines}

def label(mode: PolicyMode, episode: Episode) -> Episode:
  match mode:
    case Warmup{}: label_returns(episode)
    case Guided{simulations,depth}: label_returns(episode)
    case Quality{simulations,depth,guidance,limits}: label_returns(episode)
    case _: episode

def run_with(+objective: Reward.Objective, +mode: PolicyMode, limit: Nat, +seed: U32, model: Model.Model,
  quality: Maybe<&2,F32>) -> Episode:
  label(mode,play(limit,mode,seed,Game.init(),Search.Evaluation{model,Model.scratch(),objective},
    Streams{seed,U32.xor(seed,2779096485)},Statistics{0n,0n,[],quality,0n}))

def run(+mode: PolicyMode, limit: Nat, seed: U32, model: Model.Model) -> Episode:
  match mode:
    case Quality{simulations,depth,guidance,limits}:
      run_with(Reward.Quality{},Quality{simulations,depth,guidance,limits},limit,seed,model,Some{0.0})
    case WorstCase{simulations,depth,limits}:
      run_with(Reward.Quality{},WorstCase{simulations,depth,limits},limit,seed,model,Some{0.0})
    case ordinary: run_with(Reward.Survival{},ordinary,limit,seed,model,None{})

# Give each worker its own weight allocation. The learner retains its own snapshot.
def clone_result(weights: Array<F32> & Array<F32>) -> Model.Model & Model.Model:
  (first,second) = weights
  (Model.Model{first},Model.Model{second})

def clone_model(model: Model.Model) -> Model.Model & Model.Model:
  Model.Model{weights} = model
  clone_result(Array.clone(F32,weights))

def run_pair(parallel: Bool, models: Model.Model & Model.Model,
  left: Model.Model -> +List<Episode>, right: Model.Model -> +List<Episode>) -> +List<Episode>:
  match parallel models:
    case True{} Tuple{first,second}:
      a b = left(first) right(second)
      List.append(&2,Episode,a,b)
    case False{} Tuple{first,second}:
      a = left(first)
      b = right(second)
      List.append(&2,Episode,a,b)

def group(depth: Nat, +parallel: Bool, +mode: PolicyMode, +limit: Nat, +seed: U32, model: Model.Model) -> +List<Episode>:
  match depth:
    case 0n: [run(mode,limit,seed,model)]
    case 1n++p:
      +after = U32.add(seed,U32.shln(1,p))
      run_pair(parallel,clone_model(model),
        weights => group(p,parallel,mode,limit,seed,weights),
        weights => group(p,parallel,mode,limit,after,weights))
