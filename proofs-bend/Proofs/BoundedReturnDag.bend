import Base
import ../Tetris/Game.bend as G
import ../Tetris/Return.bend as R
import ../Tetris/ReturnDag.bend as D
import ../Tetris/BoundedReturnDag.bend as B
import ../Tetris/Policy.bend as P
import ./ReturnDag.bend as S
import ./Equality.bend as Q
import ./Arithmetic.bend as A

def continuation(+depth: Nat, +ref: Nat, +state: G.State, +older: +List<D.DagNode>, +goal: R.ReturnTarget,
  checked: {B.continuation(depth,ref,state,older,goal) == True{} : Bool}, programs: D.Programs(older,goal)) ->
  S.TreeProof(goal,state,S.previous(depth)):
  match depth ref:
    case 0n _: Empty.absurd(S.TreeProof(goal,state,0n),A.false_true(checked))
    case 1n+ +p 0n: (R.Finish{},(checked,{==}))
    case 1n 1n+r: Empty.absurd(S.TreeProof(goal,state,0n),A.false_true(checked))
    case 1n+1n+ +p 1n+ +r:
      S.referenced(1n+p,state,D.lookup(1n+r,older),goal,checked,S.lookup_program(1n+r,older,goal,programs))

def outcome(+depth: Nat, +ref: Nat, +older: +List<D.DagNode>, +goal: R.ReturnTarget, +actual: G.Outcome,
  checked: {B.outcome(depth,ref,older,goal,actual) == True{} : Bool}, programs: D.Programs(older,goal)) ->
  S.Successful(actual,goal,S.previous(depth)):
  match actual:
    case G.Invalid{}: Empty.absurd(S.Successful(G.Invalid{},goal,S.previous(depth)),A.false_true(checked))
    case G.TopOut{}: Empty.absurd(S.Successful(G.TopOut{},goal,S.previous(depth)),A.false_true(checked))
    case G.Played{+state,+lines}:
      (state,(lines,({==},continuation(depth,ref,state,older,goal,checked,programs))))

def edge(+depth: Nat, +choice: D.DagEdge, +older: +List<D.DagNode>, +goal: R.ReturnTarget, +drawn: Maybe<&2,G.Turn>,
  checked: {B.edge(depth,choice,older,goal,drawn) == True{} : Bool}, programs: D.Programs(older,goal)) ->
  S.EdgeProof(goal,drawn,S.previous(depth)):
  match choice drawn:
    case D.DagEdge{code,ref} None{}:
      (R.ReturnEdge{D.move(code),G.init(),R.Finish{}},({==},{==}))
    case D.DagEdge{+code,+ref} Some{+turn}:
      S.edge_from_success(turn,code,goal,S.previous(depth),
        outcome(depth,ref,older,goal,P.play_move(turn,D.move(code)),
          Q.and_right(Nat.is_lt(code,40n),B.outcome(depth,ref,older,goal,P.play_move(turn,D.move(code))),checked),programs))

def node(+node: D.DagNode, +older: +List<D.DagNode>, +goal: R.ReturnTarget,
  +checked: {B.local(node,older,goal) == True{} : Bool}, +certificates: D.Programs(older,goal)) ->
  D.Program(goal,D.origin(node),D.rank(node)):
  match node:
    case D.DagNode{+id,0n,+state,+o,+i,+s,+z,+t,+l,+j}:
      Empty.absurd(D.Program(goal,state,0n),A.false_true(
        Q.and_left(Nat.is_lt(0n,0n),Bool.and(P.node_valid(state),R.all(B.edge(0n,o,older,goal,G.draw(state,G.O{})),B.edge(0n,i,older,goal,G.draw(state,G.I{})),B.edge(0n,s,older,goal,G.draw(state,G.S{})),B.edge(0n,z,older,goal,G.draw(state,G.Z{})),B.edge(0n,t,older,goal,G.draw(state,G.T{})),B.edge(0n,l,older,goal,G.draw(state,G.L{})),B.edge(0n,j,older,goal,G.draw(state,G.J{})))),
          Q.and_right(D.ordered(id,older),Bool.and(Nat.is_lt(0n,0n),Bool.and(P.node_valid(state),R.all(B.edge(0n,o,older,goal,G.draw(state,G.O{})),B.edge(0n,i,older,goal,G.draw(state,G.I{})),B.edge(0n,s,older,goal,G.draw(state,G.S{})),B.edge(0n,z,older,goal,G.draw(state,G.Z{})),B.edge(0n,t,older,goal,G.draw(state,G.T{})),B.edge(0n,l,older,goal,G.draw(state,G.L{})),B.edge(0n,j,older,goal,G.draw(state,G.J{}))))),checked))))
    case D.DagNode{+id,1n+ +p,+state,+o,+i,+s,+z,+t,+l,+j}:
      +r0 = Q.and_right(D.ordered(id,older),Bool.and(Nat.is_lt(0n,1n+p),Bool.and(P.node_valid(state),R.all(B.edge(1n+p,o,older,goal,G.draw(state,G.O{})),B.edge(1n+p,i,older,goal,G.draw(state,G.I{})),B.edge(1n+p,s,older,goal,G.draw(state,G.S{})),B.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),B.edge(1n+p,t,older,goal,G.draw(state,G.T{})),B.edge(1n+p,l,older,goal,G.draw(state,G.L{})),B.edge(1n+p,j,older,goal,G.draw(state,G.J{}))))),checked)
      +r1 = Q.and_right(Nat.is_lt(0n,1n+p),Bool.and(P.node_valid(state),R.all(B.edge(1n+p,o,older,goal,G.draw(state,G.O{})),B.edge(1n+p,i,older,goal,G.draw(state,G.I{})),B.edge(1n+p,s,older,goal,G.draw(state,G.S{})),B.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),B.edge(1n+p,t,older,goal,G.draw(state,G.T{})),B.edge(1n+p,l,older,goal,G.draw(state,G.L{})),B.edge(1n+p,j,older,goal,G.draw(state,G.J{})))),r0)
      +valid = Q.and_left(P.node_valid(state),R.all(B.edge(1n+p,o,older,goal,G.draw(state,G.O{})),B.edge(1n+p,i,older,goal,G.draw(state,G.I{})),B.edge(1n+p,s,older,goal,G.draw(state,G.S{})),B.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),B.edge(1n+p,t,older,goal,G.draw(state,G.T{})),B.edge(1n+p,l,older,goal,G.draw(state,G.L{})),B.edge(1n+p,j,older,goal,G.draw(state,G.J{}))),r1)
      +steps = Q.and_right(P.node_valid(state),R.all(B.edge(1n+p,o,older,goal,G.draw(state,G.O{})),B.edge(1n+p,i,older,goal,G.draw(state,G.I{})),B.edge(1n+p,s,older,goal,G.draw(state,G.S{})),B.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),B.edge(1n+p,t,older,goal,G.draw(state,G.T{})),B.edge(1n+p,l,older,goal,G.draw(state,G.L{})),B.edge(1n+p,j,older,goal,G.draw(state,G.J{}))),r1)
      +eo = Q.and_left(B.edge(1n+p,o,older,goal,G.draw(state,G.O{})),Bool.and(B.edge(1n+p,i,older,goal,G.draw(state,G.I{})),Bool.and(B.edge(1n+p,s,older,goal,G.draw(state,G.S{})),Bool.and(B.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),Bool.and(B.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(B.edge(1n+p,l,older,goal,G.draw(state,G.L{})),B.edge(1n+p,j,older,goal,G.draw(state,G.J{}))))))),steps)
      +r2 = Q.and_right(B.edge(1n+p,o,older,goal,G.draw(state,G.O{})),Bool.and(B.edge(1n+p,i,older,goal,G.draw(state,G.I{})),Bool.and(B.edge(1n+p,s,older,goal,G.draw(state,G.S{})),Bool.and(B.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),Bool.and(B.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(B.edge(1n+p,l,older,goal,G.draw(state,G.L{})),B.edge(1n+p,j,older,goal,G.draw(state,G.J{}))))))),steps)
      +ei = Q.and_left(B.edge(1n+p,i,older,goal,G.draw(state,G.I{})),Bool.and(B.edge(1n+p,s,older,goal,G.draw(state,G.S{})),Bool.and(B.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),Bool.and(B.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(B.edge(1n+p,l,older,goal,G.draw(state,G.L{})),B.edge(1n+p,j,older,goal,G.draw(state,G.J{})))))),r2)
      +r3 = Q.and_right(B.edge(1n+p,i,older,goal,G.draw(state,G.I{})),Bool.and(B.edge(1n+p,s,older,goal,G.draw(state,G.S{})),Bool.and(B.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),Bool.and(B.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(B.edge(1n+p,l,older,goal,G.draw(state,G.L{})),B.edge(1n+p,j,older,goal,G.draw(state,G.J{})))))),r2)
      +es = Q.and_left(B.edge(1n+p,s,older,goal,G.draw(state,G.S{})),Bool.and(B.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),Bool.and(B.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(B.edge(1n+p,l,older,goal,G.draw(state,G.L{})),B.edge(1n+p,j,older,goal,G.draw(state,G.J{}))))),r3)
      +r4 = Q.and_right(B.edge(1n+p,s,older,goal,G.draw(state,G.S{})),Bool.and(B.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),Bool.and(B.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(B.edge(1n+p,l,older,goal,G.draw(state,G.L{})),B.edge(1n+p,j,older,goal,G.draw(state,G.J{}))))),r3)
      +ez = Q.and_left(B.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),Bool.and(B.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(B.edge(1n+p,l,older,goal,G.draw(state,G.L{})),B.edge(1n+p,j,older,goal,G.draw(state,G.J{})))),r4)
      +r5 = Q.and_right(B.edge(1n+p,z,older,goal,G.draw(state,G.Z{})),Bool.and(B.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(B.edge(1n+p,l,older,goal,G.draw(state,G.L{})),B.edge(1n+p,j,older,goal,G.draw(state,G.J{})))),r4)
      +et = Q.and_left(B.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(B.edge(1n+p,l,older,goal,G.draw(state,G.L{})),B.edge(1n+p,j,older,goal,G.draw(state,G.J{}))),r5)
      +r6 = Q.and_right(B.edge(1n+p,t,older,goal,G.draw(state,G.T{})),Bool.and(B.edge(1n+p,l,older,goal,G.draw(state,G.L{})),B.edge(1n+p,j,older,goal,G.draw(state,G.J{}))),r5)
      +el = Q.and_left(B.edge(1n+p,l,older,goal,G.draw(state,G.L{})),B.edge(1n+p,j,older,goal,G.draw(state,G.J{})),r6)
      +r7 = Q.and_right(B.edge(1n+p,l,older,goal,G.draw(state,G.L{})),B.edge(1n+p,j,older,goal,G.draw(state,G.J{})),r6)
      +ej = r7
      S.assemble(state,goal,p,valid,
        edge(1n+p,o,older,goal,G.draw(state,G.O{}),eo,certificates),
        edge(1n+p,i,older,goal,G.draw(state,G.I{}),ei,certificates),
        edge(1n+p,s,older,goal,G.draw(state,G.S{}),es,certificates),
        edge(1n+p,z,older,goal,G.draw(state,G.Z{}),ez,certificates),
        edge(1n+p,t,older,goal,G.draw(state,G.T{}),et,certificates),
        edge(1n+p,l,older,goal,G.draw(state,G.L{}),el,certificates),
        edge(1n+p,j,older,goal,G.draw(state,G.J{}),ej,certificates))

def programs(+nodes: +List<D.DagNode>, +goal: R.ReturnTarget, +checked: {B.check(nodes,goal) == True{} : Bool}) -> D.Programs(nodes,goal):
  match nodes:
    case Nil{}: Unit{}
    case Con{+head,+older}:
      +certificates = programs(older,goal,Q.and_right(B.local(head,older,goal),B.check(older,goal),checked))
      (node(head,older,goal,Q.and_left(B.local(head,older,goal),B.check(older,goal),checked),certificates),certificates)

def sound(+nodes: +List<D.DagNode>, +goal: R.ReturnTarget, +id: Nat, +state: G.State, +depth: Nat,
  +checked: {B.accepts(nodes,goal,id,state,depth) == True{} : Bool}) -> D.Program(goal,state,depth):
  S.root(state,depth,D.lookup(id,nodes),goal,
    Q.and_right(B.check(nodes,goal),D.root_matches(state,depth,D.lookup(id,nodes)),checked),
    S.lookup_program(id,nodes,goal,programs(nodes,goal,
      Q.and_left(B.check(nodes,goal),D.root_matches(state,depth,D.lookup(id,nodes)),checked))))

def continuation_refines(+depth: Nat, +ref: Nat, +state: G.State, +older: +List<D.DagNode>, +goal: R.ReturnTarget,
  checked: {D.continuation(depth,ref,state,older,goal) == True{} : Bool}) ->
  {B.continuation(depth,ref,state,older,goal) == True{} : Bool}:
  match depth ref:
    case 0n _: checked
    case 1n 0n: checked
    case 1n 1n+r: checked
    case 1n+1n+ +p 0n:
      Empty.absurd({B.continuation(1n+1n+p,0n,state,older,goal) == True{} : Bool},A.false_true(checked))
    case 1n+1n+p 1n+r: checked

def outcome_refines(+depth: Nat, +ref: Nat, +older: +List<D.DagNode>, +goal: R.ReturnTarget, +actual: G.Outcome,
  checked: {D.outcome(depth,ref,older,goal,actual) == True{} : Bool}) ->
  {B.outcome(depth,ref,older,goal,actual) == True{} : Bool}:
  match actual:
    case G.Invalid{}: checked
    case G.TopOut{}: checked
    case G.Played{+state,lines}: continuation_refines(depth,ref,state,older,goal,checked)

def edge_refines(+depth: Nat, +choice: D.DagEdge, +older: +List<D.DagNode>, +goal: R.ReturnTarget, +drawn: Maybe<&2,G.Turn>,
  +checked: {D.edge(depth,choice,older,goal,drawn) == True{} : Bool}) ->
  {B.edge(depth,choice,older,goal,drawn) == True{} : Bool}:
  match choice drawn:
    case D.DagEdge{code,ref} None{}: checked
    case D.DagEdge{+code,+ref} Some{+turn}:
      S.conjunction(Nat.is_lt(code,40n),B.outcome(depth,ref,older,goal,P.play_move(turn,D.move(code))),
        Q.and_left(Nat.is_lt(code,40n),D.outcome(depth,ref,older,goal,P.play_move(turn,D.move(code))),checked),
        outcome_refines(depth,ref,older,goal,P.play_move(turn,D.move(code)),
          Q.and_right(Nat.is_lt(code,40n),D.outcome(depth,ref,older,goal,P.play_move(turn,D.move(code))),checked)))

def local_refines(+node: D.DagNode, +older: +List<D.DagNode>, +goal: R.ReturnTarget,
  +checked: {D.local(node,older,goal) == True{} : Bool}) -> {B.local(node,older,goal) == True{} : Bool}:
  D.DagNode{+id,+depth,+state,+o,+i,+s,+z,+t,+l,+j} = node
  +ordered = Q.and_left(D.ordered(id,older),Bool.and(Nat.is_lt(0n,depth),Bool.and(P.node_valid(state),R.all(D.edge(depth,o,older,goal,G.draw(state,G.O{})),D.edge(depth,i,older,goal,G.draw(state,G.I{})),D.edge(depth,s,older,goal,G.draw(state,G.S{})),D.edge(depth,z,older,goal,G.draw(state,G.Z{})),D.edge(depth,t,older,goal,G.draw(state,G.T{})),D.edge(depth,l,older,goal,G.draw(state,G.L{})),D.edge(depth,j,older,goal,G.draw(state,G.J{}))))),checked)
  +r0 = Q.and_right(D.ordered(id,older),Bool.and(Nat.is_lt(0n,depth),Bool.and(P.node_valid(state),R.all(D.edge(depth,o,older,goal,G.draw(state,G.O{})),D.edge(depth,i,older,goal,G.draw(state,G.I{})),D.edge(depth,s,older,goal,G.draw(state,G.S{})),D.edge(depth,z,older,goal,G.draw(state,G.Z{})),D.edge(depth,t,older,goal,G.draw(state,G.T{})),D.edge(depth,l,older,goal,G.draw(state,G.L{})),D.edge(depth,j,older,goal,G.draw(state,G.J{}))))),checked)
  +positive = Q.and_left(Nat.is_lt(0n,depth),Bool.and(P.node_valid(state),R.all(D.edge(depth,o,older,goal,G.draw(state,G.O{})),D.edge(depth,i,older,goal,G.draw(state,G.I{})),D.edge(depth,s,older,goal,G.draw(state,G.S{})),D.edge(depth,z,older,goal,G.draw(state,G.Z{})),D.edge(depth,t,older,goal,G.draw(state,G.T{})),D.edge(depth,l,older,goal,G.draw(state,G.L{})),D.edge(depth,j,older,goal,G.draw(state,G.J{})))),r0)
  +r1 = Q.and_right(Nat.is_lt(0n,depth),Bool.and(P.node_valid(state),R.all(D.edge(depth,o,older,goal,G.draw(state,G.O{})),D.edge(depth,i,older,goal,G.draw(state,G.I{})),D.edge(depth,s,older,goal,G.draw(state,G.S{})),D.edge(depth,z,older,goal,G.draw(state,G.Z{})),D.edge(depth,t,older,goal,G.draw(state,G.T{})),D.edge(depth,l,older,goal,G.draw(state,G.L{})),D.edge(depth,j,older,goal,G.draw(state,G.J{})))),r0)
  +valid = Q.and_left(P.node_valid(state),R.all(D.edge(depth,o,older,goal,G.draw(state,G.O{})),D.edge(depth,i,older,goal,G.draw(state,G.I{})),D.edge(depth,s,older,goal,G.draw(state,G.S{})),D.edge(depth,z,older,goal,G.draw(state,G.Z{})),D.edge(depth,t,older,goal,G.draw(state,G.T{})),D.edge(depth,l,older,goal,G.draw(state,G.L{})),D.edge(depth,j,older,goal,G.draw(state,G.J{}))),r1)
  +steps = Q.and_right(P.node_valid(state),R.all(D.edge(depth,o,older,goal,G.draw(state,G.O{})),D.edge(depth,i,older,goal,G.draw(state,G.I{})),D.edge(depth,s,older,goal,G.draw(state,G.S{})),D.edge(depth,z,older,goal,G.draw(state,G.Z{})),D.edge(depth,t,older,goal,G.draw(state,G.T{})),D.edge(depth,l,older,goal,G.draw(state,G.L{})),D.edge(depth,j,older,goal,G.draw(state,G.J{}))),r1)
  +eo = Q.and_left(D.edge(depth,o,older,goal,G.draw(state,G.O{})),Bool.and(D.edge(depth,i,older,goal,G.draw(state,G.I{})),Bool.and(D.edge(depth,s,older,goal,G.draw(state,G.S{})),Bool.and(D.edge(depth,z,older,goal,G.draw(state,G.Z{})),Bool.and(D.edge(depth,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(depth,l,older,goal,G.draw(state,G.L{})),D.edge(depth,j,older,goal,G.draw(state,G.J{}))))))),steps)
  +s0 = Q.and_right(D.edge(depth,o,older,goal,G.draw(state,G.O{})),Bool.and(D.edge(depth,i,older,goal,G.draw(state,G.I{})),Bool.and(D.edge(depth,s,older,goal,G.draw(state,G.S{})),Bool.and(D.edge(depth,z,older,goal,G.draw(state,G.Z{})),Bool.and(D.edge(depth,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(depth,l,older,goal,G.draw(state,G.L{})),D.edge(depth,j,older,goal,G.draw(state,G.J{}))))))),steps)
  +ei = Q.and_left(D.edge(depth,i,older,goal,G.draw(state,G.I{})),Bool.and(D.edge(depth,s,older,goal,G.draw(state,G.S{})),Bool.and(D.edge(depth,z,older,goal,G.draw(state,G.Z{})),Bool.and(D.edge(depth,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(depth,l,older,goal,G.draw(state,G.L{})),D.edge(depth,j,older,goal,G.draw(state,G.J{})))))),s0)
  +s1 = Q.and_right(D.edge(depth,i,older,goal,G.draw(state,G.I{})),Bool.and(D.edge(depth,s,older,goal,G.draw(state,G.S{})),Bool.and(D.edge(depth,z,older,goal,G.draw(state,G.Z{})),Bool.and(D.edge(depth,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(depth,l,older,goal,G.draw(state,G.L{})),D.edge(depth,j,older,goal,G.draw(state,G.J{})))))),s0)
  +es = Q.and_left(D.edge(depth,s,older,goal,G.draw(state,G.S{})),Bool.and(D.edge(depth,z,older,goal,G.draw(state,G.Z{})),Bool.and(D.edge(depth,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(depth,l,older,goal,G.draw(state,G.L{})),D.edge(depth,j,older,goal,G.draw(state,G.J{}))))),s1)
  +s2 = Q.and_right(D.edge(depth,s,older,goal,G.draw(state,G.S{})),Bool.and(D.edge(depth,z,older,goal,G.draw(state,G.Z{})),Bool.and(D.edge(depth,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(depth,l,older,goal,G.draw(state,G.L{})),D.edge(depth,j,older,goal,G.draw(state,G.J{}))))),s1)
  +ez = Q.and_left(D.edge(depth,z,older,goal,G.draw(state,G.Z{})),Bool.and(D.edge(depth,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(depth,l,older,goal,G.draw(state,G.L{})),D.edge(depth,j,older,goal,G.draw(state,G.J{})))),s2)
  +s3 = Q.and_right(D.edge(depth,z,older,goal,G.draw(state,G.Z{})),Bool.and(D.edge(depth,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(depth,l,older,goal,G.draw(state,G.L{})),D.edge(depth,j,older,goal,G.draw(state,G.J{})))),s2)
  +et = Q.and_left(D.edge(depth,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(depth,l,older,goal,G.draw(state,G.L{})),D.edge(depth,j,older,goal,G.draw(state,G.J{}))),s3)
  +s4 = Q.and_right(D.edge(depth,t,older,goal,G.draw(state,G.T{})),Bool.and(D.edge(depth,l,older,goal,G.draw(state,G.L{})),D.edge(depth,j,older,goal,G.draw(state,G.J{}))),s3)
  +el = Q.and_left(D.edge(depth,l,older,goal,G.draw(state,G.L{})),D.edge(depth,j,older,goal,G.draw(state,G.J{})),s4)
  +s5 = Q.and_right(D.edge(depth,l,older,goal,G.draw(state,G.L{})),D.edge(depth,j,older,goal,G.draw(state,G.J{})),s4)
  +ej = s5
  S.conjunction(D.ordered(id,older),Bool.and(Nat.is_lt(0n,depth),Bool.and(P.node_valid(state),R.all(B.edge(depth,o,older,goal,G.draw(state,G.O{})),B.edge(depth,i,older,goal,G.draw(state,G.I{})),B.edge(depth,s,older,goal,G.draw(state,G.S{})),B.edge(depth,z,older,goal,G.draw(state,G.Z{})),B.edge(depth,t,older,goal,G.draw(state,G.T{})),B.edge(depth,l,older,goal,G.draw(state,G.L{})),B.edge(depth,j,older,goal,G.draw(state,G.J{}))))),ordered,
    S.conjunction(Nat.is_lt(0n,depth),Bool.and(P.node_valid(state),R.all(B.edge(depth,o,older,goal,G.draw(state,G.O{})),B.edge(depth,i,older,goal,G.draw(state,G.I{})),B.edge(depth,s,older,goal,G.draw(state,G.S{})),B.edge(depth,z,older,goal,G.draw(state,G.Z{})),B.edge(depth,t,older,goal,G.draw(state,G.T{})),B.edge(depth,l,older,goal,G.draw(state,G.L{})),B.edge(depth,j,older,goal,G.draw(state,G.J{})))),positive,
      S.conjunction(P.node_valid(state),R.all(B.edge(depth,o,older,goal,G.draw(state,G.O{})),B.edge(depth,i,older,goal,G.draw(state,G.I{})),B.edge(depth,s,older,goal,G.draw(state,G.S{})),B.edge(depth,z,older,goal,G.draw(state,G.Z{})),B.edge(depth,t,older,goal,G.draw(state,G.T{})),B.edge(depth,l,older,goal,G.draw(state,G.L{})),B.edge(depth,j,older,goal,G.draw(state,G.J{}))),valid,
        S.all_true(B.edge(depth,o,older,goal,G.draw(state,G.O{})),B.edge(depth,i,older,goal,G.draw(state,G.I{})),B.edge(depth,s,older,goal,G.draw(state,G.S{})),B.edge(depth,z,older,goal,G.draw(state,G.Z{})),B.edge(depth,t,older,goal,G.draw(state,G.T{})),B.edge(depth,l,older,goal,G.draw(state,G.L{})),B.edge(depth,j,older,goal,G.draw(state,G.J{})),
          edge_refines(depth,o,older,goal,G.draw(state,G.O{}),eo),
          edge_refines(depth,i,older,goal,G.draw(state,G.I{}),ei),
          edge_refines(depth,s,older,goal,G.draw(state,G.S{}),es),
          edge_refines(depth,z,older,goal,G.draw(state,G.Z{}),ez),
          edge_refines(depth,t,older,goal,G.draw(state,G.T{}),et),
          edge_refines(depth,l,older,goal,G.draw(state,G.L{}),el),
          edge_refines(depth,j,older,goal,G.draw(state,G.J{}),ej)))))

def check_refines(+nodes: +List<D.DagNode>, +goal: R.ReturnTarget,
  +checked: {D.check(nodes,goal) == True{} : Bool}) -> {B.check(nodes,goal) == True{} : Bool}:
  match nodes:
    case Nil{}: {==}
    case Con{+head,+older}:
      S.conjunction(B.local(head,older,goal),B.check(older,goal),
        local_refines(head,older,goal,Q.and_left(D.local(head,older,goal),D.check(older,goal),checked)),
        check_refines(older,goal,Q.and_right(D.local(head,older,goal),D.check(older,goal),checked)))

def refines(+nodes: +List<D.DagNode>, +goal: R.ReturnTarget, +id: Nat, +state: G.State, +depth: Nat,
  +checked: {D.accepts(nodes,goal,id,state,depth) == True{} : Bool}) -> {B.accepts(nodes,goal,id,state,depth) == True{} : Bool}:
  S.conjunction(B.check(nodes,goal),D.root_matches(state,depth,D.lookup(id,nodes)),
    check_refines(nodes,goal,Q.and_left(D.check(nodes,goal),D.root_matches(state,depth,D.lookup(id,nodes)),checked)),
    Q.and_right(D.check(nodes,goal),D.root_matches(state,depth,D.lookup(id,nodes)),checked))
