# Bounded placement beams with an expectation over each complete legal draw set.
import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Tetris/Predecessor.bend as Moves
import ./Reward.bend as Reward
import ./Search.bend as Search

type Estimate is Type:
  Estimate{eval: Search.Evaluation, value: F32, evaluations: Nat}

type Choice is Type:
  Choice{eval: Search.Evaluation, move: Maybe<&2,Policy.AtlasMove>, value: F32, evaluations: Nat}

type Ranked is Data:
  Ranked{move: Policy.AtlasMove, state: Game.State, reward: F32, value: F32}

type Rated is Type:
  Rated{eval: Search.Evaluation, moves: +List<Ranked>, evaluations: Nat}

# Limit expensive model evaluations to the best Dellacherie candidates.
def prior_candidates() -> Nat:
  8n

def cheaper(left: Search.Costed, right: Search.Costed) -> Bool:
  Search.Costed{a,x} = left
  Search.Costed{b,y} = right
  Nat.is_le(x,y)

def shortlist(+turn: Game.Turn) -> +List<Search.Costed>:
  Game.Turn{board,bag,+piece} = turn
  edges = Search.candidates(Game.Turn{board,bag,piece},Moves.actions(piece))
  costs = Search.costs(Search.Dellacherie{},Game.Turn{board,bag,piece},edges)
  List.take(&2,Search.Costed,List.sort(Search.Costed,cheaper,costs),prior_candidates())

def frontier(result: Search.Visit) -> Estimate:
  match result:
    case Search.Visit{eval,Search.Node{turn,Nil{},n,mass},seed,Some{value}}: Estimate{eval,value,0n}
    case Search.Visit{eval,tree,seed,Some{value}}: Estimate{eval,value,1n}
    case Search.Visit{eval,tree,seed,None{}}: Estimate{eval,0.0,0n}

def leaf(turn: Game.Turn, eval: Search.Evaluation) -> Estimate:
  frontier(Search.first_visit(turn,eval,0))

def with_draw(result: Estimate, total: F32, work: Nat,
  next: Search.Evaluation -> F32 -> Nat -> Estimate) -> Estimate:
  Estimate{eval,value,evaluations} = result
  next(eval,F32.add(total,value),Nat.add(work,evaluations))

def sum_draws(~judge: Game.Turn -> Search.Evaluation -> Estimate, turns: +List<Game.Turn>,
  eval: Search.Evaluation, total: F32, work: Nat) -> Estimate:
  match turns:
    case Nil{}: Estimate{eval,total,work}
    case Con{turn,rest}:
      with_draw(judge(turn,eval),total,work,
        scorer => sum => count => sum_draws(~judge,rest,scorer,sum,count))

def expected(result: Estimate, count: Nat, immediate: F32) -> Estimate:
  Estimate{eval,value,evaluations} = result
  average = F32.div(value,Search.number(Nat.max(1n,count)))
  Estimate{eval,Reward.backup(immediate,average),evaluations}

def placement(~judge: Game.Turn -> Search.Evaluation -> Estimate, +state: Game.State, reward: F32,
  eval: Search.Evaluation) -> Estimate:
  +turns = Search.legal_draws(Game.pieces(),state)
  expected(sum_draws(~judge,turns,eval,0.0,0n),List.length(&2,Game.Turn,turns),reward)

def prepend(move: Ranked, work: Nat, rest: Rated) -> Rated:
  Rated{eval,moves,count} = rest
  Rated{eval,Con{move,moves},Nat.add(work,count)}

def rated_move(move: Policy.AtlasMove, state: Game.State, reward: F32, result: Estimate,
  next: Search.Evaluation -> Rated) -> Rated:
  Estimate{eval,value,work} = result
  prepend(Ranked{move,state,reward,value},work,next(eval))

def rate(~judge: Game.Turn -> Search.Evaluation -> Estimate, move: Policy.AtlasMove, +state: Game.State,
  +reward: F32, eval: Search.Evaluation, next: Search.Evaluation -> Rated) -> Rated:
  rated_move(move,state,reward,placement(~judge,state,reward,eval),next)

def first_rating(move: Policy.AtlasMove, +state: Game.State, eval: Search.Evaluation,
  next: Search.Evaluation -> Rated) -> Rated:
  Search.Evaluation{model,scratch,+objective} = eval
  rate(~leaf,move,state,Reward.placement(objective,state),Search.Evaluation{model,scratch,objective},next)

def rank_moves(edges: +List<Search.Costed>, eval: Search.Evaluation) -> Rated:
  match edges:
    case Nil{}: Rated{eval,[],0n}
    case Con{Search.Costed{Search.Edge{move,state,lines,visits,total,children,prior,reward},cost},rest}:
      first_rating(move,state,eval,scorer => rank_moves(rest,scorer))

def rescore(~judge: Game.Turn -> Search.Evaluation -> Estimate, moves: +List<Ranked>, eval: Search.Evaluation) -> Rated:
  match moves:
    case Nil{}: Rated{eval,[],0n}
    case Con{Ranked{move,state,reward,value},rest}:
      rate(~judge,move,state,reward,eval,scorer => rescore(~judge,rest,scorer))

def better(left: Ranked, right: Ranked) -> Bool:
  Ranked{a,b,c,x} = left
  Ranked{d,e,f,y} = right
  F32.is_ge(x,y)

def picked(eval: Search.Evaluation, work: Nat, candidates: +List<Ranked>) -> Choice:
  match candidates:
    case Nil{}: Choice{eval,None{},0.0,work}
    case Con{Ranked{move,state,reward,value},rest}: Choice{eval,Some{move},value,work}

def best(extra: Nat, rated: Rated) -> Choice:
  Rated{eval,moves,work} = rated
  picked(eval,Nat.add(extra,work),List.sort(Ranked,better,moves))

def deepen(~judge: Game.Turn -> Search.Evaluation -> Estimate, width: Nat, shallow: Rated) -> Choice:
  Rated{eval,moves,work} = shallow
  chosen = List.take(&2,Ranked,List.sort(Ranked,better,moves),width)
  best(work,rescore(~judge,chosen,eval))

def value_of(choice: Choice) -> Estimate:
  Choice{eval,move,value,work} = choice
  Estimate{eval,value,work}

def decide(depth: Nat, +width: Nat, turn: Game.Turn, eval: Search.Evaluation) -> Choice:
  match depth:
    case 0n: best(0n,rank_moves(shortlist(turn),eval))
    case 1n+0n: best(0n,rank_moves(shortlist(turn),eval))
    case 2n++p:
      deepen(~(next => scorer => value_of(decide(1n+p,width,next,scorer))),width,rank_moves(shortlist(turn),eval))

def result(choice: Choice, seed: U32) -> Search.SearchResult:
  Choice{eval,move,value,work} = choice
  Search.SearchResult{eval,seed,move,value,work,True{}}

def search(width: Nat, depth: Nat, turn: Game.Turn, eval: Search.Evaluation, seed: U32) -> Search.SearchResult:
  result(decide(depth,Nat.max(1n,width),turn,eval),seed)
