# A decision tree over exact visible turns. The next piece is a sampled chance edge.
import Base
import ../Tetris/Equality.bend as Equality
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Tetris/Predecessor.bend as Moves
import ./BoardEnvelope.bend as Envelope
import ./Model.bend as Model
import ./Reward.bend as Reward
import ./Prior.bend as Prior
import ./SurvivalTeacher.bend as Teacher

type Guidance is Data:
  Uniform{}
  HeightAndHoles{}
  Dellacherie{}

type Evaluation is Type:
  Evaluation{model: Model.Model, scratch: Array<F32>, objective: Reward.Objective}

type Draw is Data:
  Draw{turn: Game.Turn, seed: U32}
  NoDraw{seed: U32}

type Tree is Data:
  Unseen{turn: Game.Turn}
  Pending{turn: Game.Turn}
  Node{turn: Game.Turn, edges: +List<Edge>, visits: Nat, mass: F32}

type Edge is Data:
  Edge{move: Policy.AtlasMove, state: Game.State, lines: Nat, visits: Nat, total: F32, draws: +List<Child>, prior: F32, reward: Maybe<&2,F32>}

type Child is Data:
  Child{piece: U32, tree: Tree}

type Visit is Type:
  Visit{eval: Evaluation, tree: Tree, seed: U32, score: Maybe<&2,F32>}

type EdgeVisit is Type:
  EdgeVisit{eval: Evaluation, edge: Edge, seed: U32, score: Maybe<&2,F32>}

type Walk is Type:
  Walk{eval: Evaluation, edges: +List<Edge>, seed: U32, score: Maybe<&2,F32>}

type SearchResult is Type:
  SearchResult{eval: Evaluation, seed: U32, move: Maybe<&2,Policy.AtlasMove>, value: F32, visits: Nat, complete: Bool}

# Each turn appears in canonical piece order, with exhausted bags refilled by Game.draw.
def keep_draw(drawn: Maybe<&2,Game.Turn>, rest: +List<Game.Turn>) -> +List<Game.Turn>:
  match drawn:
    case None{}: rest
    case Some{turn}: Con{turn,rest}

def legal_draws(pieces: +List<Game.Piece>, +state: Game.State) -> +List<Game.Turn>:
  match pieces:
    case Nil{}: []
    case Con{piece,rest}: keep_draw(Game.draw(state,piece),legal_draws(rest,state))

def draw_at(index: Nat, turns: +List<Game.Turn>, seed: U32) -> Draw:
  match index turns:
    case _ Nil{}: NoDraw{seed}
    case 0n Con{turn,rest}: Draw{turn,seed}
    case 1n+p Con{turn,rest}: draw_at(p,rest,seed)

def use_index(valid: Bool, index: U32, turns: +List<Game.Turn>, seed: U32, retry: Unit -> Draw) -> Draw:
  match valid:
    case False{}: retry(Unit{})
    case True{}: draw_at(U32.to_nat(index),turns,seed)

# Rejection sampling gives each available piece the same number of random words.
# Exhaustion is reported independently from a loss of the game.
def draw_sample(fuel: Nat, +count: U32, +lower: U32, seed: U32, +turns: +List<Game.Turn>) -> Draw:
  match fuel:
    case 0n: NoDraw{seed}
    case 1n+p:
      +next = Model.next_random(seed)
      use_index(U32.is_ge(next,lower),U32.mod(next,count),turns,next,
        unit => draw_sample(p,count,lower,next,turns))

def draw_from(turns: +List<Game.Turn>, seed: U32) -> Draw:
  match turns:
    case Nil{}: NoDraw{seed}
    case Con{+turn,+rest}:
      +available : +List<Game.Turn> = Con{turn,rest}
      +count = U32.from_nat(1n+List.length(&2,Game.Turn,rest))
      draw_sample(32n,count,U32.mod(U32.sub(0,count),count),seed,available)

def sample_draw(state: Game.State, seed: U32) -> Draw:
  draw_from(legal_draws(Game.pieces(),state),seed)

def already_present(+state: Game.State, +lines: Nat, edges: +List<Edge>) -> Bool:
  match edges:
    case Nil{}: False{}
    case Con{Edge{move,next,cleared,n,total,children,prior,reward},rest}:
      Bool.or(Bool.and(Equality.state_same(state,next),Nat.is_eq(lines,cleared)),already_present(state,lines,rest))

def new_edge(+rest: +List<Edge>, move: Policy.AtlasMove, state: Game.State, lines: Nat, repeated: Bool) -> +List<Edge>:
  match repeated:
    case True{}: rest
    case False{}: Con{Edge{move,state,lines,0n,0.0,[],1.0,None{}},rest}

def add_edge(move: Policy.AtlasMove, outcome: Game.Outcome, +rest: +List<Edge>) -> +List<Edge>:
  match outcome:
    case Game.Played{+next,+lines}: new_edge(rest,move,next,lines,already_present(next,lines,rest))
    case _: rest

def candidates_with(+limits: Envelope.Limits, +turn: Game.Turn, moves: +List<Policy.AtlasMove>) -> +List<Edge>:
  match moves:
    case Nil{}: []
    case Con{+move,rest}:
      add_edge(move,Envelope.play(limits,turn,move),candidates_with(limits,turn,rest))

def candidates(turn: Game.Turn, moves: +List<Policy.AtlasMove>) -> +List<Edge>:
  candidates_with(Envelope.Unbounded{},turn,moves)

def played(outcome: Game.Outcome) -> Bool:
  match outcome:
    case Game.Played{state,lines}: True{}
    case _: False{}

# A nonempty candidate list needs only one successful canonical hard drop.
def has_play_with(+limits: Envelope.Limits, moves: +List<Policy.AtlasMove>, +turn: Game.Turn, found: Bool) -> Bool:
  match moves found:
    case _ True{}: True{}
    case Nil{} False{}: False{}
    case Con{move,rest} False{}: has_play_with(limits,rest,turn,played(Envelope.play(limits,turn,move)))

def has_play(moves: +List<Policy.AtlasMove>, turn: Game.Turn, found: Bool) -> Bool:
  has_play_with(Envelope.Unbounded{},moves,turn,found)

def number(n: Nat) -> F32:
  U32.to_f32(U32.from_nat(n))

def column_cost(+column: U32) -> Nat:
  +height = Game.height(column)
  Nat.add(height,Nat.mul(8n,Nat.sub(height,U32.popcount(column))))

def board_cost(board: Game.Board) -> Nat:
  Game.Board{a,b,c,d,e,f,g,h,i,j} = board
  Nat.add(Nat.add(Nat.add(column_cost(a),column_cost(b)),Nat.add(column_cost(c),column_cost(d))),
    Nat.add(Nat.add(column_cost(e),column_cost(f)),Nat.add(Nat.add(column_cost(g),column_cost(h)),Nat.add(column_cost(i),column_cost(j)))))

def edge_cost(edge: Edge) -> Nat:
  Edge{move,Game.State{board,remaining},lines,visits,total,children,prior,reward} = edge
  board_cost(board)

type Priors is Data:
  Priors{edges: +List<Edge>, mass: F32}

type Costed is Data:
  Costed{edge: Edge, cost: Nat}

def use_prior(guidance: Guidance) -> Bool:
  match guidance:
    case Uniform{}: False{}
    case _: True{}

def decay(guidance: Guidance) -> F32:
  match guidance:
    case Dellacherie{}: 0.15
    case _: 0.12

def prior_cost(guidance: Guidance, turn: Game.Turn, edge: Edge) -> Nat:
  match guidance:
    case Dellacherie{}:
      Edge{move,state,lines,visits,total,children,prior,reward} = edge
      Prior.cost(turn,move,state,lines)
    case _: edge_cost(edge)

# Calculate the geometry score once for each edge. The later passes only
# locate the minimum and normalize relative weights in the original order.
def costs(+guidance: Guidance, +turn: Game.Turn, edges: +List<Edge>) -> +List<Costed>:
  match edges:
    case Nil{}: []
    case Con{+edge,rest}: Con{Costed{edge,prior_cost(guidance,turn,edge)},costs(guidance,turn,rest)}

def min_cost(edges: +List<Costed>, current: Nat) -> Nat:
  match edges:
    case Nil{}: current
    case Con{Costed{edge,cost},rest}: min_cost(rest,Nat.min(current,cost))

def weight_edge(edge: Edge, +weight: F32, rest: Priors) -> Priors:
  Edge{move,state,lines,visits,total,draws,prior,reward} = edge
  Priors{tail,mass} = rest
  Priors{Con{Edge{move,state,lines,visits,total,draws,weight,reward},tail},F32.add(mass,weight)}

def weight_edges(edges: +List<Costed>, +minimum: Nat, +rate: F32) -> Priors:
  match edges:
    case Nil{}: Priors{[],0.0}
    case Con{Costed{edge,cost},rest}:
      weight = F32.add(0.001,F32.exp(F32.neg(F32.mul(rate,number(Nat.sub(cost,minimum))))))
      weight_edge(edge,weight,weight_edges(rest,minimum,rate))

def relative_weights(edges: +List<Costed>, rate: F32) -> Priors:
  match edges:
    case Nil{}: Priors{[],0.0}
    case Con{+head,+rest}:
      Costed{edge,+cost} = head
      weight_edges(Con{Costed{edge,cost},rest},min_cost(rest,cost),rate)

def priors(+guidance: Guidance, turn: Game.Turn, +edges: +List<Edge>) -> Priors:
  match guidance:
    case Uniform{}: Priors{edges,number(List.length(&2,Edge,edges))}
    case +other: relative_weights(costs(other,turn,edges),decay(other))

def opened(turn: Game.Turn, weights: Priors) -> Tree:
  Priors{edges,mass} = weights
  Node{turn,edges,0n,mass}

def open_with(limits: Envelope.Limits, guidance: Guidance, +turn: Game.Turn) -> Tree:
  Game.Turn{board,remaining,piece} = turn
  opened(turn,priors(guidance,turn,candidates_with(limits,turn,Moves.actions(piece))))

def open(turn: Game.Turn) -> Tree:
  open_with(Envelope.Unbounded{},Uniform{},turn)

def evaluated(tree: Tree, result: Model.Forward, objective: Reward.Objective, seed: U32) -> Visit:
  Model.Forward{model,buffer,logit,active} = result
  Visit{Evaluation{model,buffer,objective},tree,seed,Some{Model.sigmoid(logit)}}

def evaluate_leaf(+turn: Game.Turn, tree: Tree, eval: Evaluation, seed: U32) -> Visit:
  Evaluation{model,buffer,objective} = eval
  evaluated(tree,Model.forward(model,turn,buffer),objective,seed)

def checked_leaf(+turn: Game.Turn, eval: Evaluation, seed: U32, live: Bool) -> Visit:
  match live:
    case False{}: Visit{eval,Node{turn,[],0n,0.0},seed,Some{0.0}}
    case True{}: evaluate_leaf(turn,Pending{turn},eval,seed)

def leaf(tree: Tree, eval: Evaluation, seed: U32) -> Visit:
  match tree:
    case Node{turn,Nil{},visits,mass}: Visit{eval,Node{turn,[],visits,mass},seed,Some{0.0}}
    case Node{+turn,edges,visits,mass}: evaluate_leaf(turn,Node{turn,edges,visits,mass},eval,seed)
    case Pending{+turn}: evaluate_leaf(turn,Pending{turn},eval,seed)
    case Unseen{turn}: Visit{eval,Unseen{turn},seed,None{}}

# Expansion and prior scoring happen on the first descent through a live
# leaf. A leaf that is only evaluated never needs all its successors.
def first_visit_with(limits: Envelope.Limits, +turn: Game.Turn, eval: Evaluation, seed: U32) -> Visit:
  Game.Turn{board,remaining,piece} = turn
  checked_leaf(turn,eval,seed,has_play_with(limits,Moves.actions(piece),turn,False{}))

def first_visit(turn: Game.Turn, eval: Evaluation, seed: U32) -> Visit:
  first_visit_with(Envelope.Unbounded{},turn,eval,seed)

def priority(guided: Bool, visits: Nat, total: F32, +exploration: F32) -> F32:
  match guided visits:
    case False{} 0n: F32.div(1.0,0.0)
    case True{} 0n: exploration
    case _ 1n+p:
      +n : Nat = 1n+p
      F32.add(F32.div(total,number(n)),F32.div(exploration,number(1n+n)))

type Pick is Data:
  Pick{index: Nat, score: F32}

def pick_if(+new: Pick, +best: Pick, larger: Bool) -> Pick:
  match larger:
    case True{}: new
    case False{}: best

def pick_score(index: Nat, score: F32, best: Pick) -> Pick:
  Pick{+current,+value} = best
  +next = score
  pick_if(Pick{index,next},Pick{current,value},F32.is_gt(next,value))

def best_edge(+guided: Bool, edges: +List<Edge>, +index: Nat, +exploration: F32, best: Pick) -> Nat:
  match edges:
    case Nil{}:
      Pick{selected,value} = best
      selected
    case Con{Edge{move,state,lines,visits,total,draws,prior,reward},rest}:
      best_edge(guided,rest,1n+index,exploration,pick_score(index,priority(guided,visits,total,F32.mul(exploration,prior)),best))

def existing_if(same: Bool, child: Tree, other: Unit -> Tree) -> Tree:
  match same:
    case True{}: child
    case False{}: other(Unit{})

def child_of(children: +List<Child>, +piece: U32, +turn: Game.Turn) -> Tree:
  match children:
    case Nil{}: Unseen{turn}
    case Con{Child{key,tree},rest}: existing_if(U32.is_eq(piece,key),tree,unit => child_of(rest,piece,turn))

def put_child_if(same: Bool, old: Child, rest: +List<Child>, new: Child, next: Unit -> +List<Child>) -> +List<Child>:
  match same:
    case False{}: Con{old,next(Unit{})}
    case True{}: Con{new,rest}

def put_child(children: +List<Child>, +piece: U32, +tree: Tree) -> +List<Child>:
  match children:
    case Nil{}: [Child{piece,tree}]
    case Con{Child{+key,old},+rest}:
      put_child_if(U32.is_eq(piece,key),Child{key,old},rest,Child{piece,tree},unit => put_child(rest,piece,tree))

def edge_reward(cached: Maybe<&2,F32>, objective: Reward.Objective, state: Game.State) -> F32:
  match cached:
    case None{}: Reward.placement(objective,state)
    case Some{reward}: reward

def edge_backup(edge: Edge, visit: Visit, piece: U32) -> EdgeVisit:
  match edge visit:
    case original Visit{eval,tree,seed,None{}}: EdgeVisit{eval,original,seed,None{}}
    case Edge{move,+state,lines,visits,total,children,prior,cached} Visit{Evaluation{model,buffer,+objective},tree,seed,Some{value}}:
      +reward = edge_reward(cached,objective,state)
      +score = Reward.backup(reward,value)
      result : Edge = Edge{move,state,lines,1n+visits,F32.add(total,score),put_child(children,piece,tree),prior,Some{reward}}
      EdgeVisit{Evaluation{model,buffer,objective},result,seed,Some{score}}

def visit_child(edge: Edge, +turn: Game.Turn, eval: Evaluation, seed: U32,
  next: Tree -> Evaluation -> U32 -> Visit) -> EdgeVisit:
  Edge{move,state,lines,visits,total,+children,prior,reward} = edge
  Game.Turn{board,remaining,piece} = turn
  +key = Game.piece_mask(piece)
  edge_backup(Edge{move,state,lines,visits,total,children,prior,reward},next(child_of(children,key,turn),eval,seed),key)

def edge_draw(edge: Edge, draw: Draw, eval: Evaluation, next: Tree -> Evaluation -> U32 -> Visit) -> EdgeVisit:
  match draw:
    case NoDraw{seed}: EdgeVisit{eval,edge,seed,None{}}
    case Draw{turn,seed}: visit_child(edge,turn,eval,seed,next)

def visit_edge(edge: Edge, eval: Evaluation, seed: U32, next: Tree -> Evaluation -> U32 -> Visit) -> EdgeVisit:
  Edge{move,+state,lines,visits,total,children,prior,reward} = edge
  edge_draw(Edge{move,state,lines,visits,total,children,prior,reward},sample_draw(state,seed),eval,next)

def selected(rest: +List<Edge>, visit: EdgeVisit) -> Walk:
  EdgeVisit{eval,edge,seed,score} = visit
  Walk{eval,Con{edge,rest},seed,score}

def prepend(edge: Edge, result: Walk) -> Walk:
  Walk{eval,edges,seed,score} = result
  Walk{eval,Con{edge,edges},seed,score}

def walk(index: Nat, edges: +List<Edge>, eval: Evaluation, seed: U32, next: Tree -> Evaluation -> U32 -> Visit) -> Walk:
  match index edges:
    case _ Nil{}: Walk{eval,[],seed,None{}}
    case 0n Con{edge,rest}: selected(rest,visit_edge(edge,eval,seed,next))
    case 1n+p Con{edge,rest}: prepend(edge,walk(p,rest,eval,seed,next))

def node_backup(turn: Game.Turn, visits: Nat, mass: F32, result: Walk) -> Visit:
  match result:
    case Walk{eval,edges,seed,None{}}: Visit{eval,Node{turn,edges,visits,mass},seed,None{}}
    case Walk{eval,edges,seed,Some{value}}: Visit{eval,Node{turn,edges,1n+visits,mass},seed,Some{value}}

def explore(visits: Nat, mass: F32) -> F32:
  F32.div(F32.mul(1.25,F32.sqrt(number(1n+visits))),mass)

def descend(guided: Bool, tree: Tree, eval: Evaluation, seed: U32,
  next: Tree -> Evaluation -> U32 -> Visit) -> Visit:
  match tree:
    case Node{turn,Con{+head,+tail},+visits,+mass}:
      +edges : +List<Edge> = Con{head,tail}
      index = best_edge(guided,edges,0n,explore(visits,mass),Pick{0n,F32.neg(F32.div(1.0,0.0))})
      node_backup(turn,visits,mass,walk(index,edges,eval,seed,next))
    case other: leaf(other,eval,seed)

def simulate(+limits: Envelope.Limits, +guidance: Guidance, depth: Nat, tree: Tree, eval: Evaluation, seed: U32) -> Visit:
  match depth tree:
    case _ Unseen{turn}: first_visit_with(limits,turn,eval,seed)
    case 0n known: leaf(known,eval,seed)
    case 1n+p Pending{turn}:
      descend(use_prior(guidance),open_with(limits,guidance,turn),eval,seed,t => scorer => rng => simulate(limits,guidance,p,t,scorer,rng))
    case 1n+p expanded:
      descend(use_prior(guidance),expanded,eval,seed,t => scorer => rng => simulate(limits,guidance,p,t,scorer,rng))

def prefer_edge(+candidate: Edge, +best: Edge, higher: Bool) -> Edge:
  match higher:
    case False{}: best
    case True{}: candidate

def more_visited(+candidate: Edge, +best: Edge) -> Edge:
  Edge{cm,cs,cl,cv,ct,cc,cp,cr} = candidate
  Edge{bm,bs,bl,bv,bt,bc,bp,br} = best
  prefer_edge(candidate,best,Nat.is_lt(bv,cv))

def most_visited(edges: +List<Edge>, best: Edge) -> Edge:
  match edges:
    case Nil{}: best
    case Con{edge,rest}: most_visited(rest,more_visited(edge,best))

def chosen(edge: Edge, eval: Evaluation, seed: U32, visits: Nat) -> SearchResult:
  match edge:
    case Edge{move,state,lines,0n,total,draws,prior,reward}: SearchResult{eval,seed,None{},0.0,visits,False{}}
    case Edge{move,state,lines,1n+p,total,draws,prior,reward}: SearchResult{eval,seed,Some{move},F32.div(total,number(1n+p)),visits,True{}}

def finish(tree: Tree, eval: Evaluation, seed: U32) -> SearchResult:
  match tree:
    case Node{turn,Nil{},visits,mass}: SearchResult{eval,seed,None{},0.0,visits,True{}}
    case Node{turn,Con{head,rest},visits,mass}: chosen(most_visited(rest,head),eval,seed,visits)
    case _: SearchResult{eval,seed,None{},0.0,0n,False{}}

def continue_search(result: Visit, next: Tree -> Evaluation -> U32 -> SearchResult) -> SearchResult:
  match result:
    case Visit{eval,tree,seed,None{}}: SearchResult{eval,seed,None{},0.0,0n,False{}}
    case Visit{eval,tree,seed,Some{value}}: next(tree,eval,seed)

def loop(+limits: Envelope.Limits, +guidance: Guidance, sims: Nat, +depth: Nat, tree: Tree, eval: Evaluation, seed: U32) -> SearchResult:
  match sims tree:
    case _ Node{turn,Nil{},visits,mass}: finish(Node{turn,[],visits,mass},eval,seed)
    case 0n rest: finish(rest,eval,seed)
    case 1n+p rest:
      continue_search(simulate(limits,guidance,depth,rest,eval,seed),t => scorer => rng => loop(limits,guidance,p,depth,t,scorer,rng))

def search_with_limits(+limits: Envelope.Limits, +guidance: Guidance, sims: Nat, depth: Nat, +turn: Game.Turn, eval: Evaluation, seed: U32) -> SearchResult:
  loop(limits,guidance,sims,Nat.max(1n,depth),open_with(limits,guidance,turn),eval,seed)

def search(guidance: Guidance, sims: Nat, depth: Nat, turn: Game.Turn, eval: Evaluation, seed: U32) -> SearchResult:
  search_with_limits(Envelope.Unbounded{},guidance,sims,depth,turn,eval,seed)

def keep_safe(edge: Edge, rest: +List<Edge>, safe: Bool) -> +List<Edge>:
  match safe:
    case True{}: Con{edge,rest}
    case False{}: rest

def safe_edges(+plies: Nat, +limits: Envelope.Limits, edges: +List<Edge>) -> +List<Edge>:
  match edges:
    case Nil{}: []
    case Con{+edge,rest}:
      Edge{move,state,lines,visits,total,children,prior,reward} = edge
      keep_safe(edge,safe_edges(plies,limits,rest),Teacher.survives(plies,limits,state))

type TeacherRoot is Data:
  TeacherRoot{edges: +List<Edge>, guaranteed: Nat}

def strongest(plies: Nat, +limits: Envelope.Limits, +edges: +List<Edge>, passing: +List<Edge>) -> TeacherRoot:
  match plies passing:
    case 0n Nil{}: TeacherRoot{[],0n}
    case 1n++p Nil{}: strongest(p,limits,edges,safe_edges(p,limits,edges))
    case n good: TeacherRoot{good,1n+n}

def with_target(target: F32, result: SearchResult) -> SearchResult:
  SearchResult{eval,seed,move,value,visits,complete} = result
  SearchResult{eval,seed,move,target,visits,complete}

def select_from_teacher(root: TeacherRoot, +limits: Envelope.Limits, +guidance: Guidance,
  sims: Nat, depth: Nat, +turn: Game.Turn, eval: Evaluation, seed: U32) -> SearchResult:
  TeacherRoot{edges,guaranteed} = root
  +root : Tree = opened(turn,priors(guidance,turn,edges))
  with_target(F32.div(number(guaranteed),number(1n+Teacher.max_future_plies())),loop(limits,guidance,sims,Nat.max(1n,depth),root,eval,seed))

def search_with_teacher(+limits: Envelope.Limits, +guidance: Guidance, sims: Nat, depth: Nat, +turn: Game.Turn, eval: Evaluation, seed: U32) -> SearchResult:
  Game.Turn{board,remaining,piece} = turn
  +edges : +List<Edge> = candidates_with(limits,turn,Moves.actions(piece))
  +future = Teacher.max_future_plies()
  select_from_teacher(strongest(future,limits,edges,safe_edges(future,limits,edges)),
    limits,guidance,sims,depth,turn,eval,seed)
