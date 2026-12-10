import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Equality.bend as Keys
import ../Tetris/Reflection.bend as Mirror
import ../Tetris/ReflectionPolicy.bend as Moves
import ../Tetris/Return.bend as R
import ../Tetris/ReturnDag.bend as Dag
import ../Tetris/ReturnBank.bend as Bank
import ./Arithmetic.bend as Arithmetic
import ./Equality.bend as Equality
import ./Policy.bend as Policy
import ./Reflection.bend as BoardMirror
import ./ReflectionBag.bend as BagMirror
import ./ReflectionPolicy.bend as PlayMirror
import ./ReturnBranches.bend as Branches

# 24. Reflection of checked returns

def bag_high_bits(bag: U32) ->
  {U32.shrn(bag, 7n) == U32.shrn(Mirror.mask(bag), 7n) : U32}:
  match bag:
    case U32{WCon{o,WCon{i,WCon{s,WCon{z,WCon{t,WCon{l,WCon{j,rest}}}}}}}}: {==}

# Reflecting a complete state preserves admission, including the raw bag guard.
def node_valid(+state: G.State) ->
  {P.node_valid(state) == P.node_valid(Mirror.state(state)) : Bool}:
  match state:
    case G.State{+board,+bag}:
      %Equal.sym(U32,G.full_rows(board),G.full_rows(Mirror.board(board)),BoardMirror.full_rows(board)) :
        {Bool.and(U32.is_zero(_), Bool.and(Bool.not(G.is_lost(board)), U32.is_zero(U32.shrn(bag, 7n)))) == P.node_valid(Mirror.state(G.State{board,bag})) : Bool}
      %Equal.sym(Bool,G.is_lost(board),G.is_lost(Mirror.board(board)),BoardMirror.loss(board)) :
        {Bool.and(U32.is_zero(G.full_rows(Mirror.board(board))), Bool.and(Bool.not(_), U32.is_zero(U32.shrn(bag, 7n)))) == P.node_valid(Mirror.state(G.State{board,bag})) : Bool}
      %Equal.sym(U32,U32.shrn(bag,7n),U32.shrn(Mirror.mask(bag),7n),bag_high_bits(bag)) :
        {Bool.and(U32.is_zero(G.full_rows(Mirror.board(board))), Bool.and(Bool.not(G.is_lost(Mirror.board(board))), U32.is_zero(_))) == P.node_valid(Mirror.state(G.State{board,bag})) : Bool}
      {==}

def Symmetric(+goal: R.ReturnTarget) -> Type:
  @+state: G.State -> {R.target(goal,state) == True{} : Bool} ->
    {R.target(goal,Mirror.state(state)) == True{} : Bool}

def CheckedTree(+goal: R.ReturnTarget, +state: G.State) -> Type:
  Exists(R.ReturnTree, tree => {R.check(tree,goal,state) == True{} : Bool})

def CheckedEdge(+goal: R.ReturnTarget, +drawn: Maybe<&2,G.Turn>) -> Type:
  Exists(R.ReturnEdge, edge => {Branches.checked(goal,drawn,edge) == True{} : Bool})

def checked_play(+goal: R.ReturnTarget, +turn: G.Turn, +move: P.AtlasMove, +next: G.State,
  +lines: Nat, +child: R.ReturnTree,
  played: {P.play_move(turn,move) == G.Played{next,lines} : G.Outcome},
  valid: {R.check(child,goal,next) == True{} : Bool}) ->
  {Branches.checked(goal,Some{turn},R.ReturnEdge{move,next,child}) == True{} : Bool}:
  %Equal.sym(G.Outcome,P.play_move(turn,move),G.Played{next,lines},played) :
    {R.outcome(next,_,R.check(child,goal,next)) == True{} : Bool}
  Policy.and_intro(Keys.state_same(next,next),R.check(child,goal,next),Equality.state_refl(next),valid)

def reflected_edge(+goal: R.ReturnTarget, +turn: G.Turn, +move: P.AtlasMove, +next: G.State,
  +lines: Nat, played: {P.play_move(turn,move) == G.Played{next,lines} : G.Outcome},
  continuation: CheckedTree(goal,Mirror.state(next))) -> CheckedEdge(goal,Some{Mirror.turn(turn)}):
  (+child,valid) = continuation
  +mirrored_move = Moves.move(turn,move)
  +mirrored_next = Mirror.state(next)
  +mirrored_turn = Mirror.turn(turn)
  (R.ReturnEdge{mirrored_move,mirrored_next,child},
    checked_play(goal,mirrored_turn,mirrored_move,mirrored_next,lines,child,
      PlayMirror.reflected_play(turn,move,next,lines,played),valid))

def mirror_played(+goal: R.ReturnTarget, +turn: G.Turn, +move: P.AtlasMove, +next: G.State,
  +child: R.ReturnTree, +actual: G.Outcome,
  played: {P.play_move(turn,move) == actual : G.Outcome},
  +checked: {R.outcome(next,actual,R.check(child,goal,next)) == True{} : Bool},
  onward: {R.check(child,goal,next) == True{} : Bool} -> CheckedTree(goal,Mirror.state(next))) ->
  CheckedEdge(goal,Some{Mirror.turn(turn)}):
  match actual:
    case G.Invalid{}: Empty.absurd(CheckedEdge(goal,Some{Mirror.turn(turn)}),Arithmetic.false_true(checked))
    case G.TopOut{}: Empty.absurd(CheckedEdge(goal,Some{Mirror.turn(turn)}),Arithmetic.false_true(checked))
    case G.Played{+state,+lines}:
      +matches = Keys.state_same(state,next)
      same = Equality.state_sound(state,next,Equality.and_left(matches,R.check(child,goal,next),checked))
      aligned = Equal.trans(G.Outcome,P.play_move(turn,move),G.Played{state,lines},G.Played{next,lines},played,
        Equal.cong(G.State,G.Outcome,value => G.Played{value,lines},state,next,same))
      reflected_edge(goal,turn,move,next,lines,aligned,
        onward(Equality.and_right(matches,R.check(child,goal,next),checked)))

def mirror_drawn(+goal: R.ReturnTarget, +move: P.AtlasMove, +next: G.State, +child: R.ReturnTree,
  +drawn: Maybe<&2,G.Turn>,
  checked: {Branches.checked(goal,drawn,R.ReturnEdge{move,next,child}) == True{} : Bool},
  onward: {R.check(child,goal,next) == True{} : Bool} -> CheckedTree(goal,Mirror.state(next))) ->
  CheckedEdge(goal,Mirror.drawn(drawn)):
  match drawn:
    case None{}: (R.ReturnEdge{move,next,child},{==})
    case Some{+turn}: mirror_played(goal,turn,move,next,child,P.play_move(turn,move),{==},checked,onward)

# Reflect a single response while delegating its smaller continuation to the caller.
def mirror_edge(+goal: R.ReturnTarget, +state: G.State, +piece: G.Piece,
  +move: P.AtlasMove, +next: G.State, +child: R.ReturnTree,
  checked: {Branches.checked(goal,G.draw(state,piece),R.ReturnEdge{move,next,child}) == True{} : Bool},
  onward: {R.check(child,goal,next) == True{} : Bool} -> CheckedTree(goal,Mirror.state(next))) ->
  Branches.Reply(Mirror.state(state),goal,Mirror.piece(piece)):
  %BagMirror.draw(state,piece) : CheckedEdge(goal,_)
  mirror_drawn(goal,move,next,child,G.draw(state,piece),checked,onward)

# Keep the root constructor's nonemptiness in the witness so it can be used as a bank row.
def MirroredTree(+tree: R.ReturnTree, +goal: R.ReturnTarget, +state: G.State) -> Type:
  Exists(R.ReturnTree, reflected =>
    {Dag.nonempty(reflected) == Dag.nonempty(tree) : Bool} &
    {R.check(reflected,goal,Mirror.state(state)) == True{} : Bool})

def continuation(+tree: R.ReturnTree, +goal: R.ReturnTarget, +state: G.State,
  mirrored: MirroredTree(tree,goal,state)) -> CheckedTree(goal,Mirror.state(state)):
  (+reflected,positive,checked) = mirrored
  (reflected,checked)

def all_split(+a: Bool,+b: Bool,+c: Bool,+d: Bool,+e: Bool,+f: Bool,+g: Bool,
  +checked: {R.all(a,b,c,d,e,f,g) == True{} : Bool}) ->
  {a == True{} : Bool} & {b == True{} : Bool} & {c == True{} : Bool} & {d == True{} : Bool} &
  {e == True{} : Bool} & {f == True{} : Bool} & {g == True{} : Bool}:
  +tail_a = Bool.and(b,Bool.and(c,Bool.and(d,Bool.and(e,Bool.and(f,g)))))
  +tail_b = Bool.and(c,Bool.and(d,Bool.and(e,Bool.and(f,g))))
  +tail_c = Bool.and(d,Bool.and(e,Bool.and(f,g)))
  +tail_d = Bool.and(e,Bool.and(f,g))
  +tail_e = Bool.and(f,g)
  +after_a = Equality.and_right(a,tail_a,checked)
  +after_b = Equality.and_right(b,tail_b,after_a)
  +after_c = Equality.and_right(c,tail_c,after_b)
  +after_d = Equality.and_right(d,tail_d,after_c)
  +after_e = Equality.and_right(e,tail_e,after_d)
  (Equality.and_left(a,tail_a,checked), Equality.and_left(b,tail_b,after_a),
   Equality.and_left(c,tail_c,after_b), Equality.and_left(d,tail_d,after_c),
   Equality.and_left(e,tail_e,after_d), Equality.and_left(f,g,after_e), Equality.and_right(f,g,after_e))

def with_all(-Result: Type, +a: Bool,+b: Bool,+c: Bool,+d: Bool,+e: Bool,+f: Bool,+g: Bool,
  proofs: {a == True{} : Bool} & {b == True{} : Bool} & {c == True{} : Bool} & {d == True{} : Bool} &
    {e == True{} : Bool} & {f == True{} : Bool} & {g == True{} : Bool},
  use: {a == True{} : Bool} -> {b == True{} : Bool} -> {c == True{} : Bool} -> {d == True{} : Bool} ->
    {e == True{} : Bool} -> {f == True{} : Bool} -> {g == True{} : Bool} -> Result) -> Result:
  (pa,pb,pc,pd,pe,pf,pg) = proofs
  use(pa,pb,pc,pd,pe,pf,pg)

def reflected_row(+goal: R.ReturnTarget, +state: G.State,
  valid: {P.node_valid(state) == True{} : Bool},
  o: Branches.Reply(state,goal,G.O{}), i: Branches.Reply(state,goal,G.I{}),
  s: Branches.Reply(state,goal,G.S{}), z: Branches.Reply(state,goal,G.Z{}),
  t: Branches.Reply(state,goal,G.T{}), l: Branches.Reply(state,goal,G.L{}),
  j: Branches.Reply(state,goal,G.J{})) ->
  Exists(R.ReturnTree, tree =>
    {Dag.nonempty(tree) == True{} : Bool} & {R.check(tree,goal,state) == True{} : Bool}):
  (+oe,po) = o
  (+ie,pi) = i
  (+se,ps) = s
  (+ze,pz) = z
  (+te,pt) = t
  (+le,pl) = l
  (+je,pj) = j
  +tree: R.ReturnTree = R.Respond{oe,ie,se,ze,te,le,je}
  (tree,{==},Branches.accepted(state,goal,oe,ie,se,ze,te,le,je,valid,po,pi,ps,pz,pt,pl,pj))

# Reflect a complete checked return while preserving whether its root plays before finishing.
def reflect_tree(~goal: R.ReturnTarget, ~symmetric: Symmetric(goal), +tree: R.ReturnTree, +state: G.State,
  +checked: {R.check(tree,goal,state) == True{} : Bool}) -> MirroredTree(tree,goal,state):
  match tree:
    case R.Finish{}:
      +valid = P.node_valid(state)
      +member = R.target(goal,state)
      +mirrored = Mirror.state(state)
      (R.Finish{},{==},Policy.and_intro(P.node_valid(mirrored),R.target(goal,mirrored),
        Equal.trans(Bool,P.node_valid(mirrored),valid,True{},
          Equal.sym(Bool,valid,P.node_valid(mirrored),node_valid(state)),Equality.and_left(valid,member,checked)),
        symmetric(state,Equality.and_right(valid,member,checked))))
    case R.Respond{R.ReturnEdge{+om,+on,+ot},R.ReturnEdge{+im,+inn,+it},R.ReturnEdge{+sm,+sn,+st},
                   R.ReturnEdge{+zm,+zn,+zt},R.ReturnEdge{+tm,+tn,+tt},R.ReturnEdge{+lm,+ln,+lt},
                   R.ReturnEdge{+jm,+jn,+jt}}:
      +o = Branches.checked(goal,G.draw(state,G.O{}),R.ReturnEdge{om,on,ot})
      +i = Branches.checked(goal,G.draw(state,G.I{}),R.ReturnEdge{im,inn,it})
      +s = Branches.checked(goal,G.draw(state,G.S{}),R.ReturnEdge{sm,sn,st})
      +z = Branches.checked(goal,G.draw(state,G.Z{}),R.ReturnEdge{zm,zn,zt})
      +t = Branches.checked(goal,G.draw(state,G.T{}),R.ReturnEdge{tm,tn,tt})
      +l = Branches.checked(goal,G.draw(state,G.L{}),R.ReturnEdge{lm,ln,lt})
      +j = Branches.checked(goal,G.draw(state,G.J{}),R.ReturnEdge{jm,jn,jt})
      +valid = P.node_valid(state)
      +branches = R.all(o,i,s,z,t,l,j)
      +mirrored = Mirror.state(state)
      admitted = Equal.trans(Bool,P.node_valid(mirrored),valid,True{},
        Equal.sym(Bool,valid,P.node_valid(mirrored),node_valid(state)),Equality.and_left(valid,branches,checked))
      with_all(MirroredTree(R.Respond{R.ReturnEdge{om,on,ot},R.ReturnEdge{im,inn,it},R.ReturnEdge{sm,sn,st},
          R.ReturnEdge{zm,zn,zt},R.ReturnEdge{tm,tn,tt},R.ReturnEdge{lm,ln,lt},R.ReturnEdge{jm,jn,jt}},goal,state),
        o,i,s,z,t,l,j,all_split(o,i,s,z,t,l,j,Equality.and_right(valid,branches,checked)),
        po => pi => ps => pz => pt => pl => pj =>
          reflected_row(goal,mirrored,admitted,
            mirror_edge(goal,state,G.O{},om,on,ot,po,
              later => continuation(ot,goal,on,reflect_tree(~goal,~symmetric,ot,on,later))),
            mirror_edge(goal,state,G.I{},im,inn,it,pi,
              later => continuation(it,goal,inn,reflect_tree(~goal,~symmetric,it,inn,later))),
            mirror_edge(goal,state,G.Z{},zm,zn,zt,pz,
              later => continuation(zt,goal,zn,reflect_tree(~goal,~symmetric,zt,zn,later))),
            mirror_edge(goal,state,G.S{},sm,sn,st,ps,
              later => continuation(st,goal,sn,reflect_tree(~goal,~symmetric,st,sn,later))),
            mirror_edge(goal,state,G.T{},tm,tn,tt,pt,
              later => continuation(tt,goal,tn,reflect_tree(~goal,~symmetric,tt,tn,later))),
            mirror_edge(goal,state,G.J{},jm,jn,jt,pj,
              later => continuation(jt,goal,jn,reflect_tree(~goal,~symmetric,jt,jn,later))),
            mirror_edge(goal,state,G.L{},lm,ln,lt,pl,
              later => continuation(lt,goal,ln,reflect_tree(~goal,~symmetric,lt,ln,later)))))

def accept_mirrored_renewal(+tree: R.ReturnTree, +goal: R.ReturnTarget, +state: G.State,
  nonempty: {Dag.nonempty(tree) == True{} : Bool}, witness: MirroredTree(tree,goal,state)) ->
  Exists(R.ReturnTree, reflected => {Bank.check_row(reflected,goal,Mirror.state(state)) == True{} : Bool}):
  (+reflected,same,checked) = witness
  (reflected,Policy.and_intro(Dag.nonempty(reflected),R.check(reflected,goal,Mirror.state(state)),
    Equal.trans(Bool,Dag.nonempty(reflected),Dag.nonempty(tree),True{},same,nonempty),checked))

# Guarantees: from an accepted positive-length return, build an accepted return from its mirror.
# The target must admit the mirror of every member.
law reflect_renewal:
  for ~goal: R.ReturnTarget
  for ~symmetric: Symmetric(goal)
  for +tree: R.ReturnTree
  for +state: G.State
  for +checked: {Bank.check_row(tree,goal,state) == True{} : Bool}
  exs reflected: R.ReturnTree
  {Bank.check_row(reflected,goal,Mirror.state(state)) == True{} : Bool}
def reflect_renewal(goal,symmetric,tree,state,checked):
  +nonempty = Dag.nonempty(tree)
  +valid = R.check(tree,goal,state)
  accept_mirrored_renewal(tree,goal,state,Equality.and_left(nonempty,valid,checked),
    reflect_tree(~goal,~symmetric,tree,state,Equality.and_right(nonempty,valid,checked)))

# Guarantees: an accepted response covers the reflected reveal at the reflected state.
# A self-mirrored state therefore needs only one response from each reveal pair.
law reflect_reply:
  for ~goal: R.ReturnTarget
  for ~symmetric: Symmetric(goal)
  for +state: G.State
  for +piece: G.Piece
  for given: Branches.Reply(state,goal,piece)
  Branches.Reply(Mirror.state(state),goal,Mirror.piece(piece))
def reflect_reply(goal,symmetric,state,piece,given):
  match given:
    case (R.ReturnEdge{+move,+next,+child},checked):
      mirror_edge(goal,state,piece,move,next,child,checked,
        later => continuation(child,goal,next,reflect_tree(~goal,~symmetric,child,next,later)))

def self_reply(~goal: R.ReturnTarget, ~symmetric: Symmetric(goal), +state: G.State, +piece: G.Piece,
  self: {Mirror.state(state) == state : G.State}, given: Branches.Reply(state,goal,piece)) ->
  Branches.Reply(state,goal,Mirror.piece(piece)):
  %self : Branches.Reply(_,goal,Mirror.piece(piece))
  reflect_reply(~goal,~symmetric,state,piece,given)

# Guarantees: five checked reveal responses suffice at a self-mirrored state of a symmetric target.
# Z reuses the reflected S response, and J reuses the reflected L response.
law self_mirrored_responses:
  for ~goal: R.ReturnTarget
  for ~symmetric: Symmetric(goal)
  for +state: G.State
  for +self: {Mirror.state(state) == state : G.State}
  for valid: {P.node_valid(state) == True{} : Bool}
  for o: Branches.Reply(state,goal,G.O{})
  for i: Branches.Reply(state,goal,G.I{})
  for t: Branches.Reply(state,goal,G.T{})
  for +s: R.ReturnEdge
  for +l: R.ReturnEdge
  for +ps: {Branches.checked(goal,G.draw(state,G.S{}),s) == True{} : Bool}
  for +pl: {Branches.checked(goal,G.draw(state,G.L{}),l) == True{} : Bool}
  Branches.Responses(state,goal)
def self_mirrored_responses(goal,symmetric,state,self,valid,o,i,t,s,l,ps,pl):
  (valid,o,i,(s,ps),self_reply(~goal,~symmetric,state,G.S{},self,(s,ps)),t,
    (l,pl),self_reply(~goal,~symmetric,state,G.L{},self,(l,pl)))
