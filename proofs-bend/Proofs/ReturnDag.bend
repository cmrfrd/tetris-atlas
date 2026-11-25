import Base
import ../Tetris/Game.bend as G
import ../Tetris/Return.bend as R
import ../Tetris/ReturnDag.bend as D
import ../Tetris/Equality.bend as E
import ../Tetris/Policy.bend as P
import ./Equality.bend as Q
import ./Arithmetic.bend as A

def nat_sound(+a: Nat, +b: Nat, checked: {Nat.is_eq(a, b) == True{} : Bool}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+p: Empty.absurd({0n == 1n+p : Nat}, A.false_true(checked))
    case 1n+p 0n: Empty.absurd({1n+p == 0n : Nat}, A.false_true(checked))
    case 1n+p 1n+q: Equal.cong(Nat, Nat, value => 1n+value, p, q, nat_sound(p, q, checked))

def conjunction(+a: Bool, +b: Bool, left: {a == True{} : Bool}, right: {b == True{} : Bool}) -> {Bool.and(a, b) == True{} : Bool}:
  %Equal.sym(Bool, a, True{}, left) : {Bool.and(_, b) == True{} : Bool}
  right

def all_true(+a: Bool, +b: Bool, +c: Bool, +d: Bool, +e: Bool, +f: Bool, +g: Bool,
  pa: {a == True{} : Bool}, pb: {b == True{} : Bool}, pc: {c == True{} : Bool}, pd: {d == True{} : Bool},
  pe: {e == True{} : Bool}, pf: {f == True{} : Bool}, pg: {g == True{} : Bool}) -> {R.all(a,b,c,d,e,f,g) == True{} : Bool}:
  conjunction(a, Bool.and(b,Bool.and(c,Bool.and(d,Bool.and(e,Bool.and(f,g))))), pa,
    conjunction(b, Bool.and(c,Bool.and(d,Bool.and(e,Bool.and(f,g)))), pb,
      conjunction(c, Bool.and(d,Bool.and(e,Bool.and(f,g))), pc,
        conjunction(d, Bool.and(e,Bool.and(f,g)), pd,
          conjunction(e, Bool.and(f,g), pe, conjunction(f,g,pf,pg))))))

def choose_program(+same: Bool, head: D.DagNode, +tail: Maybe<&2, D.DagNode>, +goal: R.ReturnTarget,
  head_program: D.Program(goal, D.origin(head), D.rank(head)), tail_program: D.Resolved(tail, goal)) ->
  D.Resolved(D.choose(same, head, tail), goal):
  match same:
    case True{}: head_program
    case False{}: tail_program

def lookup_program(+id: Nat, +nodes: +List<D.DagNode>, +goal: R.ReturnTarget, programs: D.Programs(nodes, goal)) ->
  D.Resolved(D.lookup(id, nodes), goal):
  match nodes programs:
    case Nil{} Unit{}: Unit{}
    case Con{+head, +tail} Tuple{first, rest}:
      choose_program(Nat.is_eq(id,D.identity(head)), head, D.lookup(id,tail), goal, first, lookup_program(id,tail,goal,rest))

def transport(+goal: R.ReturnTarget, +state: G.State, +other: G.State, +depth: Nat, +rank: Nat,
  same: {other == state : G.State}, equal_rank: {rank == depth : Nat}, program: D.Program(goal, other, rank)) ->
  D.Program(goal, state, depth):
  %same : D.Program(goal, _, depth)
  %equal_rank : D.Program(goal, other, _)
  program

def previous(depth: Nat) -> Nat:
  match depth:
    case 0n: 0n
    case 1n+p: p

def TreeProof(+goal: R.ReturnTarget, +state: G.State, +depth: Nat) -> Data:
  Sigma<&2, &2, R.ReturnTree, tree => Sigma<&2, &2, {R.check(tree,goal,state) == True{} : Bool}, _ => {D.bounded(tree,depth) == True{} : Bool}>>

def forget(+goal: R.ReturnTarget, +state: G.State, +depth: Nat, program: D.Program(goal,state,depth)) -> TreeProof(goal,state,depth):
  match program:
    case (tree, (checked, (nonempty, bounded))): (tree, (checked, bounded))

def referenced(+depth: Nat, +state: G.State, +found: Maybe<&2, D.DagNode>, +goal: R.ReturnTarget,
  +checked: {D.referenced(depth,state,found) == True{} : Bool}, certificate: D.Resolved(found,goal)) -> TreeProof(goal,state,depth):
  match found:
    case None{}: Empty.absurd(TreeProof(goal,state,depth), A.false_true(checked))
    case Some{+node}:
      forget(goal,state,depth,transport(goal,state,D.origin(node),depth,D.rank(node),
        Q.state_sound(D.origin(node),state,Q.and_right(Nat.is_eq(D.rank(node),depth),E.state_same(D.origin(node),state),checked)),
        nat_sound(D.rank(node),depth,Q.and_left(Nat.is_eq(D.rank(node),depth),E.state_same(D.origin(node),state),checked)),certificate))

def continuation(+depth: Nat, +ref: Nat, +state: G.State, +older: +List<D.DagNode>, +goal: R.ReturnTarget,
  checked: {D.continuation(depth,ref,state,older,goal) == True{} : Bool}, programs: D.Programs(older,goal)) ->
  TreeProof(goal,state,previous(depth)):
  match depth ref:
    case 0n _: Empty.absurd(TreeProof(goal,state,0n),A.false_true(checked))
    case 1n 0n: (R.Finish{},(checked,{==}))
    case 1n 1n+r: Empty.absurd(TreeProof(goal,state,0n),A.false_true(checked))
    case 1n+1n+p 0n: Empty.absurd(TreeProof(goal,state,1n+p),A.false_true(checked))
    case 1n+1n+p 1n+r:
      referenced(1n+p,state,D.lookup(1n+r,older),goal,checked,lookup_program(1n+r,older,goal,programs))

def Successful(+actual: G.Outcome, +goal: R.ReturnTarget, +depth: Nat) -> Data:
  Sigma<&2, &2, G.State, next => Sigma<&2, &2, Nat, lines =>
    Sigma<&2, &2, {actual == G.Played{next,lines} : G.Outcome}, _ => TreeProof(goal,next,depth)>>>

def outcome(+depth: Nat, +ref: Nat, +older: +List<D.DagNode>, +goal: R.ReturnTarget, +actual: G.Outcome,
  checked: {D.outcome(depth,ref,older,goal,actual) == True{} : Bool}, programs: D.Programs(older,goal)) ->
  Successful(actual,goal,previous(depth)):
  match actual:
    case G.Invalid{}: Empty.absurd(Successful(G.Invalid{},goal,previous(depth)),A.false_true(checked))
    case G.TopOut{}: Empty.absurd(Successful(G.TopOut{},goal,previous(depth)),A.false_true(checked))
    case G.Played{+state,+lines}:
      (state,(lines,({==},continuation(depth,ref,state,older,goal,checked,programs))))

def expanded(+edge: R.ReturnEdge, +goal: R.ReturnTarget, drawn: Maybe<&2,G.Turn>) -> Bool:
  R.ReturnEdge{move,+next,tree} = edge
  R.edge(move,next,drawn,R.check(tree,goal,next))

def child_bound(edge: R.ReturnEdge, depth: Nat) -> Bool:
  R.ReturnEdge{move,next,child} = edge
  D.bounded(child,depth)

def EdgeProof(+goal: R.ReturnTarget, +drawn: Maybe<&2,G.Turn>, +depth: Nat) -> Data:
  Sigma<&2, &2, R.ReturnEdge, edge => Sigma<&2, &2, {expanded(edge,goal,drawn) == True{} : Bool}, _ => {child_bound(edge,depth) == True{} : Bool}>>

def step_checked(+goal: R.ReturnTarget, +next: G.State, +tree: R.ReturnTree, +actual: G.Outcome, +lines: Nat,
  same: {actual == G.Played{next,lines} : G.Outcome}, checked: {R.check(tree,goal,next) == True{} : Bool}) ->
  {R.outcome(next,actual,R.check(tree,goal,next)) == True{} : Bool}:
  %Equal.sym(G.Outcome,actual,G.Played{next,lines},same) : {R.outcome(next,_,R.check(tree,goal,next)) == True{} : Bool}
  conjunction(E.state_same(next,next),R.check(tree,goal,next),Q.state_refl(next),checked)

def edge_from_success(+turn: G.Turn, +code: Nat, +goal: R.ReturnTarget, +depth: Nat,
  success: Successful(P.play_move(turn,D.move(code)),goal,depth)) -> EdgeProof(goal,Some{turn},depth):
  match success:
    case (+next,(+lines,(same,(+tree,(checked,bounded))))):
      (R.ReturnEdge{D.move(code),next,tree},
        (step_checked(goal,next,tree,P.play_move(turn,D.move(code)),lines,same,checked),bounded))

def edge(+depth: Nat, +choice: D.DagEdge, +older: +List<D.DagNode>, +goal: R.ReturnTarget, +drawn: Maybe<&2,G.Turn>,
  checked: {D.edge(depth,choice,older,goal,drawn) == True{} : Bool}, programs: D.Programs(older,goal)) ->
  EdgeProof(goal,drawn,previous(depth)):
  match choice drawn:
    case D.DagEdge{code,ref} None{}:
      (R.ReturnEdge{D.move(code),G.init(),R.Finish{}},({==},{==}))
    case D.DagEdge{+code,+ref} Some{+turn}:
      edge_from_success(turn,code,goal,previous(depth),
        outcome(depth,ref,older,goal,P.play_move(turn,D.move(code)),
          Q.and_right(Nat.is_lt(code,40n),D.outcome(depth,ref,older,goal,P.play_move(turn,D.move(code))),checked),programs))

def assemble(+state: G.State, +goal: R.ReturnTarget, +p: Nat, valid: {P.node_valid(state) == True{} : Bool},
  op: EdgeProof(goal,G.draw(state,G.O{}),p),
  ip: EdgeProof(goal,G.draw(state,G.I{}),p),
  sp: EdgeProof(goal,G.draw(state,G.S{}),p),
  zp: EdgeProof(goal,G.draw(state,G.Z{}),p),
  tp: EdgeProof(goal,G.draw(state,G.T{}),p),
  lp: EdgeProof(goal,G.draw(state,G.L{}),p),
  jp: EdgeProof(goal,G.draw(state,G.J{}),p)) -> D.Program(goal,state,1n+p):
  match op ip sp zp tp lp jp:
    case Tuple{R.ReturnEdge{+om,+on,+ot},Tuple{co,bo}}
         Tuple{R.ReturnEdge{+im,+in,+it},Tuple{ci,bi}}
         Tuple{R.ReturnEdge{+sm,+sn,+st},Tuple{cs,bs}}
         Tuple{R.ReturnEdge{+zm,+zn,+zt},Tuple{cz,bz}}
         Tuple{R.ReturnEdge{+tm,+tn,+tt},Tuple{ct,bt}}
         Tuple{R.ReturnEdge{+lm,+ln,+lt},Tuple{cl,bl}}
         Tuple{R.ReturnEdge{+jm,+jn,+jt},Tuple{cj,bj}}:
      +o = {R.ReturnEdge{om,on,ot} : R.ReturnEdge}
      +i = {R.ReturnEdge{im,in,it} : R.ReturnEdge}
      +s = {R.ReturnEdge{sm,sn,st} : R.ReturnEdge}
      +z = {R.ReturnEdge{zm,zn,zt} : R.ReturnEdge}
      +t = {R.ReturnEdge{tm,tn,tt} : R.ReturnEdge}
      +l = {R.ReturnEdge{lm,ln,lt} : R.ReturnEdge}
      +j = {R.ReturnEdge{jm,jn,jt} : R.ReturnEdge}
      (R.Respond{o,i,s,z,t,l,j},
        (conjunction(P.node_valid(state),R.all(expanded(o,goal,G.draw(state,G.O{})),expanded(i,goal,G.draw(state,G.I{})),expanded(s,goal,G.draw(state,G.S{})),expanded(z,goal,G.draw(state,G.Z{})),expanded(t,goal,G.draw(state,G.T{})),expanded(l,goal,G.draw(state,G.L{})),expanded(j,goal,G.draw(state,G.J{}))),valid,
          all_true(expanded(o,goal,G.draw(state,G.O{})),expanded(i,goal,G.draw(state,G.I{})),expanded(s,goal,G.draw(state,G.S{})),expanded(z,goal,G.draw(state,G.Z{})),expanded(t,goal,G.draw(state,G.T{})),expanded(l,goal,G.draw(state,G.L{})),expanded(j,goal,G.draw(state,G.J{})),co,ci,cs,cz,ct,cl,cj)),
         ({==},all_true(child_bound(o,p),child_bound(i,p),child_bound(s,p),child_bound(z,p),child_bound(t,p),child_bound(l,p),child_bound(j,p),bo,bi,bs,bz,bt,bl,bj))))

def node(+node: D.DagNode, +older: +List<D.DagNode>, +goal: R.ReturnTarget,
  +checked: {D.local(node,older,goal) == True{} : Bool}, +certificates: D.Programs(older,goal)) ->
  D.Program(goal,D.origin(node),D.rank(node)):
  match node:
    case D.DagNode{+id,0n,+state,+o,+i,+s,+z,+t,+l,+j}:
      Empty.absurd(D.Program(goal,state,0n),A.false_true(
        Q.and_left(Nat.is_lt(0n,0n),Bool.and(P.node_valid(state),R.all(D.edge(0n,o,older,goal,G.draw(state,G.O{})),D.edge(0n,i,older,goal,G.draw(state,G.I{})),D.edge(0n,s,older,goal,G.draw(state,G.S{})),D.edge(0n,z,older,goal,G.draw(state,G.Z{})),D.edge(0n,t,older,goal,G.draw(state,G.T{})),D.edge(0n,l,older,goal,G.draw(state,G.L{})),D.edge(0n,j,older,goal,G.draw(state,G.J{})))),
          Q.and_right(D.ordered(id,older),Bool.and(Nat.is_lt(0n,0n),Bool.and(P.node_valid(state),R.all(D.edge(0n,o,older,goal,G.draw(state,G.O{})),D.edge(0n,i,older,goal,G.draw(state,G.I{})),D.edge(0n,s,older,goal,G.draw(state,G.S{})),D.edge(0n,z,older,goal,G.draw(state,G.Z{})),D.edge(0n,t,older,goal,G.draw(state,G.T{})),D.edge(0n,l,older,goal,G.draw(state,G.L{})),D.edge(0n,j,older,goal,G.draw(state,G.J{}))))),checked))))
    case D.DagNode{+id,1n+ +p,+state,+o,+i,+s,+z,+t,+l,+j}:
      +r0 = Q.and_right(D.ordered(id,older),Bool.and(Nat.is_lt(0n,1n+p),Bool.and(P.node_valid(state),R.all(D.edge(1n+p,o,older,goal,G.draw(state,G.O{})),D.edge(1n+p,i,older,goal,G.draw(state,G.I{})),D.edge(1n+p,s,older,goal,G.draw(state,G.S{})),D.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),D.edge(1n+p,t,older,goal,G.draw(state,G.T{})),D.edge(1n+p,l,older,goal,G.draw(state,G.L{})),D.edge(1n+p,j,older,goal,G.draw(state,G.J{}))))),checked)
      +r1 = Q.and_right(Nat.is_lt(0n,1n+p),Bool.and(P.node_valid(state),R.all(D.edge(1n+p,o,older,goal,G.draw(state,G.O{})),D.edge(1n+p,i,older,goal,G.draw(state,G.I{})),D.edge(1n+p,s,older,goal,G.draw(state,G.S{})),D.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),D.edge(1n+p,t,older,goal,G.draw(state,G.T{})),D.edge(1n+p,l,older,goal,G.draw(state,G.L{})),D.edge(1n+p,j,older,goal,G.draw(state,G.J{})))),r0)
      +valid = Q.and_left(P.node_valid(state),R.all(D.edge(1n+p,o,older,goal,G.draw(state,G.O{})),D.edge(1n+p,i,older,goal,G.draw(state,G.I{})),D.edge(1n+p,s,older,goal,G.draw(state,G.S{})),D.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),D.edge(1n+p,t,older,goal,G.draw(state,G.T{})),D.edge(1n+p,l,older,goal,G.draw(state,G.L{})),D.edge(1n+p,j,older,goal,G.draw(state,G.J{}))),r1)
      +steps = Q.and_right(P.node_valid(state),R.all(D.edge(1n+p,o,older,goal,G.draw(state,G.O{})),D.edge(1n+p,i,older,goal,G.draw(state,G.I{})),D.edge(1n+p,s,older,goal,G.draw(state,G.S{})),D.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),D.edge(1n+p,t,older,goal,G.draw(state,G.T{})),D.edge(1n+p,l,older,goal,G.draw(state,G.L{})),D.edge(1n+p,j,older,goal,G.draw(state,G.J{}))),r1)
      +eo = Q.and_left(D.edge(1n+p,o,older,goal,G.draw(state,G.O{})),Bool.and(D.edge(1n+p,i,older,goal,G.draw(state,G.I{})),Bool.and(D.edge(1n+p,s,older,goal,G.draw(state,G.S{})),Bool.and(D.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),Bool.and(D.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(1n+p,l,older,goal,G.draw(state,G.L{})),D.edge(1n+p,j,older,goal,G.draw(state,G.J{}))))))),steps)
      +r2 = Q.and_right(D.edge(1n+p,o,older,goal,G.draw(state,G.O{})),Bool.and(D.edge(1n+p,i,older,goal,G.draw(state,G.I{})),Bool.and(D.edge(1n+p,s,older,goal,G.draw(state,G.S{})),Bool.and(D.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),Bool.and(D.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(1n+p,l,older,goal,G.draw(state,G.L{})),D.edge(1n+p,j,older,goal,G.draw(state,G.J{}))))))),steps)
      +ei = Q.and_left(D.edge(1n+p,i,older,goal,G.draw(state,G.I{})),Bool.and(D.edge(1n+p,s,older,goal,G.draw(state,G.S{})),Bool.and(D.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),Bool.and(D.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(1n+p,l,older,goal,G.draw(state,G.L{})),D.edge(1n+p,j,older,goal,G.draw(state,G.J{})))))),r2)
      +r3 = Q.and_right(D.edge(1n+p,i,older,goal,G.draw(state,G.I{})),Bool.and(D.edge(1n+p,s,older,goal,G.draw(state,G.S{})),Bool.and(D.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),Bool.and(D.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(1n+p,l,older,goal,G.draw(state,G.L{})),D.edge(1n+p,j,older,goal,G.draw(state,G.J{})))))),r2)
      +es = Q.and_left(D.edge(1n+p,s,older,goal,G.draw(state,G.S{})),Bool.and(D.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),Bool.and(D.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(1n+p,l,older,goal,G.draw(state,G.L{})),D.edge(1n+p,j,older,goal,G.draw(state,G.J{}))))),r3)
      +r4 = Q.and_right(D.edge(1n+p,s,older,goal,G.draw(state,G.S{})),Bool.and(D.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),Bool.and(D.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(1n+p,l,older,goal,G.draw(state,G.L{})),D.edge(1n+p,j,older,goal,G.draw(state,G.J{}))))),r3)
      +ez = Q.and_left(D.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),Bool.and(D.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(1n+p,l,older,goal,G.draw(state,G.L{})),D.edge(1n+p,j,older,goal,G.draw(state,G.J{})))),r4)
      +r5 = Q.and_right(D.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),Bool.and(D.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(1n+p,l,older,goal,G.draw(state,G.L{})),D.edge(1n+p,j,older,goal,G.draw(state,G.J{})))),r4)
      +et = Q.and_left(D.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(1n+p,l,older,goal,G.draw(state,G.L{})),D.edge(1n+p,j,older,goal,G.draw(state,G.J{}))),r5)
      +r6 = Q.and_right(D.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(1n+p,l,older,goal,G.draw(state,G.L{})),D.edge(1n+p,j,older,goal,G.draw(state,G.J{}))),r5)
      +el = Q.and_left(D.edge(1n+p,l,older,goal,G.draw(state,G.L{})),D.edge(1n+p,j,older,goal,G.draw(state,G.J{})),r6)
      +r7 = Q.and_right(D.edge(1n+p,l,older,goal,G.draw(state,G.L{})),D.edge(1n+p,j,older,goal,G.draw(state,G.J{})),r6)
      +ej = r7
      assemble(state,goal,p,valid,
        edge(1n+p,o,older,goal,G.draw(state,G.O{}),eo,certificates),
        edge(1n+p,i,older,goal,G.draw(state,G.I{}),ei,certificates),
        edge(1n+p,s,older,goal,G.draw(state,G.S{}),es,certificates),
        edge(1n+p,z,older,goal,G.draw(state,G.Z{}),ez,certificates),
        edge(1n+p,t,older,goal,G.draw(state,G.T{}),et,certificates),
        edge(1n+p,l,older,goal,G.draw(state,G.L{}),el,certificates),
        edge(1n+p,j,older,goal,G.draw(state,G.J{}),ej,certificates))

def programs(+nodes: +List<D.DagNode>, +goal: R.ReturnTarget, +checked: {D.check(nodes,goal) == True{} : Bool}) -> D.Programs(nodes,goal):
  match nodes:
    case Nil{}: Unit{}
    case Con{+head,+older}:
      +certificates = programs(older,goal,Q.and_right(D.local(head,older,goal),D.check(older,goal),checked))
      (node(head,older,goal,Q.and_left(D.local(head,older,goal),D.check(older,goal),checked),certificates),certificates)

def root(+state: G.State, +depth: Nat, +found: Maybe<&2,D.DagNode>, +goal: R.ReturnTarget,
  +checked: {D.root_matches(state,depth,found) == True{} : Bool}, certificate: D.Resolved(found,goal)) -> D.Program(goal,state,depth):
  match found:
    case None{}: Empty.absurd(D.Program(goal,state,depth),A.false_true(checked))
    case Some{+node}:
      transport(goal,state,D.origin(node),depth,D.rank(node),
        Equal.sym(G.State,state,D.origin(node),Q.state_sound(state,D.origin(node),
          Q.and_left(E.state_same(state,D.origin(node)),Nat.is_eq(depth,D.rank(node)),checked))),
        Equal.sym(Nat,depth,D.rank(node),nat_sound(depth,D.rank(node),
          Q.and_right(E.state_same(state,D.origin(node)),Nat.is_eq(depth,D.rank(node)),checked))),certificate)

def sound(+nodes: +List<D.DagNode>, +goal: R.ReturnTarget, +id: Nat, +state: G.State, +depth: Nat,
  +checked: {D.accepts(nodes,goal,id,state,depth) == True{} : Bool}) -> D.Program(goal,state,depth):
  root(state,depth,D.lookup(id,nodes),goal,
    Q.and_right(D.check(nodes,goal),D.root_matches(state,depth,D.lookup(id,nodes)),checked),
    lookup_program(id,nodes,goal,programs(nodes,goal,
      Q.and_left(D.check(nodes,goal),D.root_matches(state,depth,D.lookup(id,nodes)),checked))))

def assemble_tree(+state: G.State, +goal: R.ReturnTarget, +p: Nat, valid: {P.node_valid(state) == True{} : Bool},
  op: EdgeProof(goal,G.draw(state,G.O{}),p),
  ip: EdgeProof(goal,G.draw(state,G.I{}),p),
  sp: EdgeProof(goal,G.draw(state,G.S{}),p),
  zp: EdgeProof(goal,G.draw(state,G.Z{}),p),
  tp: EdgeProof(goal,G.draw(state,G.T{}),p),
  lp: EdgeProof(goal,G.draw(state,G.L{}),p),
  jp: EdgeProof(goal,G.draw(state,G.J{}),p)) -> TreeProof(goal,state,1n+p):
  forget(goal,state,1n+p,assemble(state,goal,p,valid,op,ip,sp,zp,tp,lp,jp))

def absent(+goal: R.ReturnTarget, +depth: Nat) -> EdgeProof(goal,None{},depth):
  (R.ReturnEdge{P.AtlasMove{G.R0{},0n},G.init(),R.Finish{}},({==},{==}))

# With exactly one bag piece remaining, only that response is required.
def assemble_single(+board: G.Board, +piece: G.Piece, +goal: R.ReturnTarget,
  valid: {P.node_valid(G.State{board,G.piece_mask(piece)}) == True{} : Bool},
  response: EdgeProof(goal,Some{G.Turn{board,0,piece}},0n)) ->
  TreeProof(goal,G.State{board,G.piece_mask(piece)},1n):
  match piece:
    case G.O{}: assemble_tree(G.State{board,G.piece_mask(G.O{})},goal,0n,valid,response,absent(goal,0n),absent(goal,0n),absent(goal,0n),absent(goal,0n),absent(goal,0n),absent(goal,0n))
    case G.I{}: assemble_tree(G.State{board,G.piece_mask(G.I{})},goal,0n,valid,absent(goal,0n),response,absent(goal,0n),absent(goal,0n),absent(goal,0n),absent(goal,0n),absent(goal,0n))
    case G.S{}: assemble_tree(G.State{board,G.piece_mask(G.S{})},goal,0n,valid,absent(goal,0n),absent(goal,0n),response,absent(goal,0n),absent(goal,0n),absent(goal,0n),absent(goal,0n))
    case G.Z{}: assemble_tree(G.State{board,G.piece_mask(G.Z{})},goal,0n,valid,absent(goal,0n),absent(goal,0n),absent(goal,0n),response,absent(goal,0n),absent(goal,0n),absent(goal,0n))
    case G.T{}: assemble_tree(G.State{board,G.piece_mask(G.T{})},goal,0n,valid,absent(goal,0n),absent(goal,0n),absent(goal,0n),absent(goal,0n),response,absent(goal,0n),absent(goal,0n))
    case G.L{}: assemble_tree(G.State{board,G.piece_mask(G.L{})},goal,0n,valid,absent(goal,0n),absent(goal,0n),absent(goal,0n),absent(goal,0n),absent(goal,0n),response,absent(goal,0n))
    case G.J{}: assemble_tree(G.State{board,G.piece_mask(G.J{})},goal,0n,valid,absent(goal,0n),absent(goal,0n),absent(goal,0n),absent(goal,0n),absent(goal,0n),absent(goal,0n),response)
