# Compute the descending class bounds on reduced two-piece bags.
import Base
import ./Game.bend as G
import ./ViabilityPartition.bend as P

# Candidate generation uses the hard-drop operation and collapses
# only the active columns. ViabilityReplay instead pads the narrow
# board and invokes the engine's full ten-column clear loop.
def compact(n: Nat,+mask: U32,+word: U32,done: Bool) -> U32:
  match n done:
    case 0n _: word
    case 1n+k True{}: word
    case 1n+k False{}:
      +keep = U32.sub(U32.shln(1,U32.ctz(mask)),1)
      +next = G.collapse_col(mask,keep)
      compact(k,next,G.collapse_col(word,keep),U32.is_zero(next))

def include(fit: Bool,a: U32,b: U32,c: U32,d: U32,e: U32,tail: +List<U32>) -> +List<U32>:
  match fit:
    case False{}: tail
    case True{}:
      Con{P.encode(a,b,c,d,e),tail}

def pack(+a: U32,+b: U32,+c: U32,+d: U32,+e: U32,tail: +List<U32>) -> +List<U32>:
  top = U32.or(U32.or(a,b),U32.or(c,U32.or(d,e)))
  include(U32.is_lt(top,16),a,b,c,d,e,tail)

def clear(+mask: U32,empty: Bool,a: U32,b: U32,c: U32,d: U32,e: U32,tail: +List<U32>) -> +List<U32>:
  match empty:
    case True{}: pack(a,b,c,d,e,tail)
    case False{}:
      pack(compact(4n,mask,a,False{}),compact(4n,mask,b,False{}),compact(4n,mask,c,False{}),
        compact(4n,mask,d,False{}),compact(4n,mask,e,False{}),tail)

def move(game: P.Game,placed: G.Board,tail: +List<U32>) -> +List<U32>:
  G.Board{+a,+b,+c,+d,+e,f,g,h,i,j} = placed
  +mask = P.full_rows(game,a,b,c,d,e)
  clear(mask,U32.is_zero(mask),a,b,c,d,e,tail)

def scan(+game: P.Game,+b: G.Board,+s: G.Shape,n: Nat,tail: +List<U32>) -> +List<U32>:
  match n:
    case 0n: tail
    case 1n++col: scan(game,b,s,col,move(game,G.merge(b,s,col),tail))

def moves(game: P.Game,+b: G.Board) -> +List<U32>:
  match game:
    case P.SquaresAndLines{}:
      scan(P.SquaresAndLines{},b,G.shape(G.I{},G.R0{}),1n,
        scan(P.SquaresAndLines{},b,G.shape(G.I{},G.R90{}),4n,[]))
    case P.SquaresAndTees{}:
      scan(P.SquaresAndTees{},b,G.shape(G.T{},G.R0{}),3n,
        scan(P.SquaresAndTees{},b,G.shape(G.T{},G.R90{}),4n,
          scan(P.SquaresAndTees{},b,G.shape(G.T{},G.R180{}),3n,
            scan(P.SquaresAndTees{},b,G.shape(G.T{},G.R270{}),4n,[]))))

type Node is Data:
  Invalid{}
  Board{id: U32,squares: +List<U32>,other: +List<U32>}

def node(+game: P.Game,f: P.Feature,key: U32,+b: G.Board,valid: Bool) -> Node:
  match valid:
    case False{}: Invalid{}
    case True{}:
      Board{P.feature(f,key,b),scan(game,b,G.shape(G.O{},G.R0{}),Nat.sub(P.width(game),1n),[]),moves(game,b)}

def build(+game: P.Game,+f: P.Feature,n: Nat,graph: Array<Node>) -> Array<Node>:
  match n:
    case 0n: graph
    case 1n++i:
      +key = U32.from_nat(i)
      +b = P.board(key)
      item = node(game,f,key,b,P.normalized(game,b))
      build(game,f,i,Array.set(Node,graph,key,item))

def found(ok: Bool,target: Array<U32>,more: Array<U32> -> Array<U32> & Bool) -> Array<U32> & Bool:
  match ok:
    case True{}: (target,True{})
    case False{}: more(target)

def hit(read: Array<U32> & U32,bit: U32,more: Array<U32> -> Array<U32> & Bool) -> Array<U32> & Bool:
  (target,flags) = read
  found(U32.is_ne(U32.and(flags,bit),0),target,more)

def any_hit(+bit: U32,xs: +List<U32>,target: Array<U32>) -> Array<U32> & Bool:
  match xs:
    case Nil{}: (target,False{})
    case Con{key,tail}:
      hit(Array.get(U32,target,key),bit,t => any_hit(bit,tail,t))

# Destructure an affine array read before continuing with its returned handle.
def read(~T: Data,~V: Data,-R: Type,pair: Array<T> & V,then: Array<T> -> @+v: V -> R) -> R:
  (table,+value) = pair
  then(table,value)

def two_tests(bit_a: U32,bit_b: U32,squares: +List<U32>,other: +List<U32>,target: Array<U32>) ->
  Array<U32> & Bool & Bool:
  read(~U32,~Bool,Array<U32> & Bool & Bool,any_hit(bit_a,squares,target),next => +a =>
    read(~U32,~Bool,Array<U32> & Bool & Bool,any_hit(bit_b,other,next),last => +b => (last,a,b)))

def singles(tests: Array<U32> & Bool & Bool) -> Array<U32> & U32:
  (target,a,b) = tests
  (target,U32.or(U32.shl(Bool.to_u32(a)),U32.shln(Bool.to_u32(b),2n)))

def first(tests: Array<U32> & Bool & Bool) -> Array<U32> & U32:
  (target,a,b) = tests
  (target,Bool.to_u32(Bool.and(a,b)))

# At a refill both first draws must work on this same board. A reply to
# O must support the other draw next and vice versa.
def evaluate(t: P.Timing,node: Node,target: Array<U32>) -> Array<U32> & U32:
  match t node:
    case _ Invalid{}: (target,0)
    case P.Refill{} Board{id,squares,other}:
      first(two_tests(P.only_other(),P.only_square(),squares,other,target))
    case P.EveryDraw{} Board{id,+squares,+other}:
      read(~U32,~U32,Array<U32> & U32,first(two_tests(P.only_other(),P.only_square(),squares,other,target)),next => +opening =>
        read(~U32,~U32,Array<U32> & U32,singles(two_tests(P.refill(),P.refill(),squares,other,next)),last => +closing =>
          (last,U32.or(opening,closing))))

type Pass is Type:
  Pass{graph: Array<Node>,target: Array<U32>,output: Array<U32>}

def intermediate(node: Node,target: Array<U32>) -> Array<U32> & U32:
  match node:
    case Invalid{}: (target,0)
    case Board{id,squares,other}: singles(two_tests(P.refill(),P.refill(),squares,other,target))

def compute_single(n: Nat,pass: Pass) -> Pass:
  match n pass:
    case 0n state: state
    case 1n++i Pass{graph,target,output}:
      read(~Node,~Node,Pass,Array.get(Node,graph,U32.from_nat(i)),rest => +item =>
        read(~U32,~U32,Pass,intermediate(item,target),next => +bits =>
          compute_single(i,Pass{rest,next,Array.set(U32,output,U32.from_nat(i),bits)})))

def previous(graph: Array<Node>,copies: Array<U32> & Array<U32>) -> Pass:
  (old,working) = copies
  Pass{graph,old,working}

def responses(+game: P.Game,t: P.Timing,graph: Array<Node>,target: Array<U32>) -> Pass:
  match t:
    case P.EveryDraw{}: previous(graph,Array.clone(U32,target))
    case P.Refill{}: compute_single(P.slots(game),Pass{graph,target,Array.new(U32,P.depth(game),0)})

# High bits count the boards in this class. Low bits are intersected
# for Lower, unioned for Upper. Always intersect with the old set first.
def aggregate(mode: P.Bound,+prior: U32,accepted: U32) -> U32:
  match mode:
    case P.Lower{}: U32.add(U32.and(prior,U32.or(U32.not(P.mask(P.EveryDraw{})),accepted)),P.count_unit())
    case P.Upper{}: U32.add(U32.or(prior,accepted),P.count_unit())

def record(mode: P.Bound,n: Node,accepted: U32,classes: Array<U32>) -> Array<U32>:
  match n:
    case Invalid{}: classes
    case Board{+id,squares,other}:
      read(~U32,~U32,Array<U32>,Array.get(U32,classes,id),rest => +prior =>
        Array.set(U32,rest,id,aggregate(mode,prior,accepted)))

def collect(+t: P.Timing,+mode: P.Bound,n: Nat,pass: Pass,classes: Array<U32>) -> Pass & Array<U32>:
  match n pass:
    case 0n state: (state,classes)
    case 1n++i Pass{graph,old,target}:
      read(~Node,~Node,Pass & Array<U32>,Array.get(Node,graph,U32.from_nat(i)),rest => +item =>
        read(~U32,~U32,Pass & Array<U32>,Array.get(U32,old,U32.from_nat(i)),prior => +before =>
          read(~U32,~U32,Pass & Array<U32>,evaluate(t,item,target),next => +bits =>
            collect(t,mode,i,Pass{rest,prior,next},record(mode,item,U32.and(bits,before),classes)))))

def initial(mode: P.Bound,t: P.Timing) -> U32:
  match mode:
    case P.Lower{}: P.mask(t)
    case P.Upper{}: 0

def lookup(n: Node,classes: Array<U32>) -> Array<U32> & U32:
  match n:
    case Invalid{}: (classes,0)
    case Board{id,squares,other}:
      read(~U32,~U32,Array<U32> & U32,Array.get(U32,classes,id),next => +bits => (next,P.flags(bits)))

type Counts is Data:
  Counts{refills: U32,singles: U32,changes: U32}

# The initial table is filled uniformly. Ignore invalid keys throughout,
# including when counting deletions on the first pass.
def add_counts(item: Node,before: U32,+after: U32,counts: Counts) -> Counts:
  match item counts:
    case Invalid{} acc: acc
    case Board{id,squares,other} Counts{boards,one,delta}:
      single = U32.add(U32.and(U32.shr(after),1),U32.shrn(after,2n))
      Counts{U32.add(boards,U32.and(after,P.refill())),U32.add(one,single),
        U32.add(delta,Bool.to_u32(U32.is_ne(before,after)))}

type Round is Type:
  Round{graph: Array<Node>,members: Array<U32>,classes: Array<U32>,counts: Counts}

def expand(n: Nat,state: Round) -> Round:
  match n state:
    case 0n result: result
    case 1n++i Round{graph,old,classes,counts}:
      read(~Node,~Node,Round,Array.get(Node,graph,U32.from_nat(i)),rest => +item =>
        read(~U32,~U32,Round,lookup(item,classes),next => +bits =>
          read(~U32,~U32,Round,Array.swap(U32,old,U32.from_nat(i),bits),updated => +before =>
            expand(i,Round{rest,updated,next,add_counts(item,before,bits,counts)}))))

def finish(game: P.Game,collected: Pass & Array<U32>) -> Round:
  (Pass{graph,old,scratch},classes) = collected
  expand(P.slots(game),Round{graph,old,classes,Counts{0,0,0}})

def step(task: P.Task,graph: Array<Node>,members: Array<U32>) -> Round:
  P.Task{+game,f,+t,+mode} = task
  pass = responses(game,t,graph,members)
  classes = Array.new(U32,P.class_depth(game,f),initial(mode,t))
  finish(game,collect(t,mode,P.slots(game),pass,classes))

# Stable implies equality of every membership bit, including both
# singleton masks for the per-draw comparison. Never interpret a cutoff
# as a fixed point.
type Snapshot is Data:
  Snapshot{boards: U32,singles: U32,root: U32,changes: U32}

type Outcome is Type:
  Outcome{stable: Bool,trace: +List<Snapshot>,members: Array<U32>,classes: Array<U32>}

def save(n: Nat,result: Round,trace: +List<Snapshot>,resume: Array<Node> -> Array<U32> -> +List<Snapshot> -> Outcome,
  stable: Bool) -> Outcome:
  match n result stable:
    case _ Round{graph,members,classes,counts} True{}: Outcome{True{},trace,members,classes}
    case 0n Round{graph,members,classes,counts} False{}: Outcome{False{},trace,members,classes}
    case 1n+k Round{graph,members,classes,counts} False{}: resume(graph,members,trace)

def observe(+n: Nat,result: Round,trace: +List<Snapshot>,
  resume: Array<Node> -> Array<U32> -> +List<Snapshot> -> Outcome) -> Outcome:
  Round{graph,members,classes,+counts} = result
  Counts{a,b,+changes} = counts
  read(~U32,~U32,Outcome,Array.get(U32,members,0),m => +root =>
    save(n,Round{graph,m,classes,counts},Con{Snapshot{a,b,root,changes},trace},resume,U32.is_zero(changes)))

def solve(+task: P.Task,left: Nat,graph: Array<Node>,members: Array<U32>,trace: +List<Snapshot>) -> Outcome:
  match left:
    case 0n: Outcome{False{},trace,members,Array.new(U32,0n,0)}
    case 1n++k:
      observe(k,step(task,graph,members),trace,g => m => log => solve(task,k,g,m,log))

def search(+task: P.Task,budget: Nat) -> Outcome:
  P.Task{+game,f,t,mode} = task
  graph = build(game,f,P.slots(game),Array.new(Node,P.depth(game),Invalid{}))
  solve(task,budget,graph,Array.new(U32,P.depth(game),P.mask(t)),[])

# For a failed upper search, store one number per class. After round i,
# any class still present has survived at least i rounds. Missing IDs
# have rank zero. The separate replay checks the local rank condition.
def mark(n: Nat,+round: U32,classes: Array<U32>,ranks: Array<U32>) -> Array<U32>:
  match n:
    case 0n: ranks
    case 1n++i:
      +key = U32.from_nat(i)
      read(~U32,~U32,Array<U32>,Array.get(U32,classes,key),xs => +entry =>
        read(~U32,~U32,Array<U32>,Array.get(U32,ranks,key),rs => +old =>
          mark(i,round,xs,Array.set(U32,rs,key,Bool.pick(U32,U32.is_zero(P.flags(entry)),old,round)))))

type Ranking is Type:
  Unresolved{}
  Excluded{ranks: Array<U32>}

def rank_if(empty: Bool,stable: Bool,ranks: Array<U32>,resume: Array<U32> -> Ranking) -> Ranking:
  match empty stable:
    case True{} _: Excluded{ranks}
    case False{} True{}: Unresolved{}
    case False{} False{}: resume(ranks)

def record_round(+size: Nat,+i: U32,ranks: Array<U32>,out: Round,
  resume: Array<Node> -> Array<U32> -> Array<U32> -> Ranking) -> Ranking:
  Round{graph,members,classes,Counts{n,_,changed}} = out
  rank_if(U32.is_zero(n),U32.is_zero(changed),ranks,rs => resume(graph,members,mark(size,i,classes,rs)))

def count_rounds(+task: P.Task,+size: Nat,left: Nat,+i: U32,graph: Array<Node>,members: Array<U32>,
  ranks: Array<U32>) -> Ranking:
  match left:
    case 0n: Unresolved{}
    case 1n+k:
      record_round(size,i,ranks,step(task,graph,members),g => m => rs =>
        count_rounds(task,size,k,U32.inc(i),g,m,rs))

def rank(+game: P.Game,+f: P.Feature,budget: Nat) -> Ranking:
  +depth = P.class_depth(game,f)
  graph = build(game,f,P.slots(game),Array.new(Node,P.depth(game),Invalid{}))
  count_rounds(P.Task{game,f,P.Refill{},P.Upper{}},Nat.pow(2n,depth),budget,1,graph,
    Array.new(U32,P.depth(game),P.refill()),Array.new(U32,depth,0))
