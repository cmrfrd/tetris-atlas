import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Return.bend as R
import ../Tetris/ReturnBank.bend as Bank
import ./Policy.bend as Logic
import ./ReturnBank.bend as Verified
import ./Equality.bend as Equality
import ../Tetris/Equality.bend as Keys

def checked(+goal: R.ReturnTarget, drawn: Maybe<&2,G.Turn>, reply: R.ReturnEdge) -> Bool:
  R.ReturnEdge{move,+next,child} = reply
  R.edge(move,next,drawn,R.check(child,goal,next))

def Reply(+state: G.State, +goal: R.ReturnTarget, +piece: G.Piece) -> Type:
  Exists(R.ReturnEdge, edge => {checked(goal,G.draw(state,piece),edge) == True{} : Bool})

# Reuse the existing successful transition and subtree check to build one reply.
def prove_reply(+state: G.State, +goal: R.ReturnTarget, +piece: G.Piece, +turn: G.Turn,
  +move: P.AtlasMove, +next: G.State, +lines: Nat, +child: R.ReturnTree,
  drawn: {G.draw(state,piece) == Some{turn} : Maybe<&2,G.Turn>},
  played: {P.play_move(turn,move) == G.Played{next,lines} : G.Outcome},
  onward: {R.check(child,goal,next) == True{} : Bool}) ->
  {checked(goal,G.draw(state,piece),R.ReturnEdge{move,next,child}) == True{} : Bool}:
  %Equal.sym(Maybe<&2,G.Turn>,G.draw(state,piece),Some{turn},drawn) :
    {checked(goal,_,R.ReturnEdge{move,next,child}) == True{} : Bool}
  %Equal.sym(G.Outcome,P.play_move(turn,move),G.Played{next,lines},played) :
    {R.outcome(next,_,R.check(child,goal,next)) == True{} : Bool}
  Logic.and_intro(Keys.state_same(next,next),R.check(child,goal,next),Equality.state_refl(next),onward)

def continue_after_play(+state: G.State, +goal: R.ReturnTarget, +piece: G.Piece, +turn: G.Turn,
  +move: P.AtlasMove, +next: G.State, +lines: Nat,
  drawn: {G.draw(state,piece) == Some{turn} : Maybe<&2,G.Turn>},
  played: {P.play_move(turn,move) == G.Played{next,lines} : G.Outcome},
  continuation: Exists(R.ReturnTree, tree => {R.check(tree,goal,next) == True{} : Bool})) ->
  Reply(state,goal,piece):
  (+child,onward) = continuation
  (R.ReturnEdge{move,next,child}, prove_reply(state,goal,piece,turn,move,next,lines,child,drawn,played,onward))

def Responses(+state: G.State, +goal: R.ReturnTarget) -> Type:
  {P.node_valid(state) == True{} : Bool} &
  Reply(state,goal,G.O{}) & Reply(state,goal,G.I{}) & Reply(state,goal,G.S{}) &
  Reply(state,goal,G.Z{}) & Reply(state,goal,G.T{}) & Reply(state,goal,G.L{}) & Reply(state,goal,G.J{})

def all(+a: Bool,+b: Bool,+c: Bool,+d: Bool,+e: Bool,+f: Bool,+g: Bool,
  pa: {a == True{} : Bool}, pb: {b == True{} : Bool}, pc: {c == True{} : Bool}, pd: {d == True{} : Bool},
  pe: {e == True{} : Bool}, pf: {f == True{} : Bool}, pg: {g == True{} : Bool}) ->
  {R.all(a,b,c,d,e,f,g) == True{} : Bool}:
  Logic.and_intro(a, R.all(True{},b,c,d,e,f,g), pa,
    Logic.and_intro(b, R.all(True{},True{},c,d,e,f,g), pb,
      Logic.and_intro(c, R.all(True{},True{},True{},d,e,f,g), pc,
        Logic.and_intro(d, Bool.and(e,Bool.and(f,g)), pd,
          Logic.and_intro(e, Bool.and(f,g), pe, Logic.and_intro(f,g,pf,pg))))))

def accepted(+state: G.State, +goal: R.ReturnTarget, +o: R.ReturnEdge, +i: R.ReturnEdge, +s: R.ReturnEdge,
  +z: R.ReturnEdge, +t: R.ReturnEdge, +l: R.ReturnEdge, +j: R.ReturnEdge,
  valid: {P.node_valid(state) == True{} : Bool},
  po: {checked(goal,G.draw(state,G.O{}),o) == True{} : Bool},
  pi: {checked(goal,G.draw(state,G.I{}),i) == True{} : Bool},
  ps: {checked(goal,G.draw(state,G.S{}),s) == True{} : Bool},
  pz: {checked(goal,G.draw(state,G.Z{}),z) == True{} : Bool},
  pt: {checked(goal,G.draw(state,G.T{}),t) == True{} : Bool},
  pl: {checked(goal,G.draw(state,G.L{}),l) == True{} : Bool},
  pj: {checked(goal,G.draw(state,G.J{}),j) == True{} : Bool}) ->
  {Bank.check_row(R.Respond{o,i,s,z,t,l,j},goal,state) == True{} : Bool}:
  match o i s z t l j:
    case R.ReturnEdge{+om,+on,+ot} R.ReturnEdge{+im,+inn,+it} R.ReturnEdge{+sm,+sn,+st}
         R.ReturnEdge{+zm,+zn,+zt} R.ReturnEdge{+tm,+tn,+tt} R.ReturnEdge{+lm,+ln,+lt} R.ReturnEdge{+jm,+jn,+jt}:
      +a = checked(goal,G.draw(state,G.O{}),R.ReturnEdge{om,on,ot})
      +b = checked(goal,G.draw(state,G.I{}),R.ReturnEdge{im,inn,it})
      +c = checked(goal,G.draw(state,G.S{}),R.ReturnEdge{sm,sn,st})
      +d = checked(goal,G.draw(state,G.Z{}),R.ReturnEdge{zm,zn,zt})
      +e = checked(goal,G.draw(state,G.T{}),R.ReturnEdge{tm,tn,tt})
      +f = checked(goal,G.draw(state,G.L{}),R.ReturnEdge{lm,ln,lt})
      +g = checked(goal,G.draw(state,G.J{}),R.ReturnEdge{jm,jn,jt})
      Logic.and_intro(P.node_valid(state),R.all(a,b,c,d,e,f,g),valid,all(a,b,c,d,e,f,g,po,pi,ps,pz,pt,pl,pj))

# A renewal root always plays before it can accept a leaf.
def renewal(+state: G.State, +goal: R.ReturnTarget, replies: Responses(state,goal)) ->
  Exists(R.ReturnTree, tree => {Bank.check_row(tree,goal,state) == True{} : Bool}):
  (valid, (+o, po), (+i, pi), (+s, ps), (+z, pz), (+t, pt), (+l, pl), (+j, pj)) = replies
  (R.Respond{o,i,s,z,t,l,j},accepted(state,goal,o,i,s,z,t,l,j,valid,po,pi,ps,pz,pt,pl,pj))

def entry_at_present_state(+state: G.State, +goal: R.ReturnTarget,
  valid: {P.node_valid(state) == True{} : Bool}, member: {R.target(goal,state) == True{} : Bool}) ->
  Exists(R.ReturnTree, tree => {R.check(tree,goal,state) == True{} : Bool}):
  (R.Finish{},Logic.and_intro(P.node_valid(state),R.target(goal,state),valid,member))

# Every listed state needs a positive-length return to the same core.
# The tree may choose different moves and endpoints for different legal draws.
def Renewals(pending: +List<G.State>, +goal: R.ReturnTarget) -> Type:
  match pending:
    case Nil{}: Unit
    case Con{state, rest}: Responses(state, goal) & Renewals(rest, goal)

def Entry(goal: R.ReturnTarget) -> Type:
  Exists(R.ReturnTree, tree =>
    {R.check(tree, goal, G.init()) == True{} : Bool})

def CheckedRows(+pending: +List<G.State>, +goal: R.ReturnTarget) -> Type:
  Exists(+List<Bank.Row>, rows =>
    {Bank.starts(rows) == pending : +List<G.State>} &
    {Bank.check(rows, goal) == True{} : Bool})

def prepend_row(+state: G.State, +rest: +List<G.State>, +goal: R.ReturnTarget,
  +tree: R.ReturnTree, head: {Bank.check_row(tree, goal, state) == True{} : Bool},
  tail: CheckedRows(rest, goal)) -> CheckedRows(Con{state, rest}, goal):
  (+rows, starts, checked) = tail
  (Con{Bank.Row{state, tree}, rows},
    Equal.cong(+List<G.State>, +List<G.State>, nodes => Con{state, nodes}, Bank.starts(rows), rest, starts),
    Logic.and_intro(Bank.check_row(tree, goal, state), Bank.check(rows, goal), head, checked))

def add_responses(+state: G.State, +rest: +List<G.State>, +goal: R.ReturnTarget,
  first: Exists(R.ReturnTree, tree => {Bank.check_row(tree, goal, state) == True{} : Bool})) ->
  CheckedRows(rest, goal) -> CheckedRows(Con{state, rest}, goal):
  (+tree, head) = first
  tail => prepend_row(state, rest, goal, tree, head, tail)

def assemble(pending: +List<G.State>, +goal: R.ReturnTarget, evidence: Renewals(pending, goal)) ->
  CheckedRows(pending, goal):
  match pending:
    case Nil{}: ([], {==}, {==})
    case Con{+state, +rest}:
      (responses, tail) = evidence
      add_responses(state, rest, goal, renewal(state, goal, responses), assemble(rest, goal, tail))

def InfinitePlay() -> Type:
  Exists(+List<Bank.Row>, rows => Exists(R.ReturnTree, entry =>
    @+pieces: +List<G.Piece> ->
    {Bank.run(pieces, rows, entry)(G.init()) == True{} : Bool}))

def align_check(+rows: +List<Bank.Row>, +nodes: +List<G.State>,
  starts: {Bank.starts(rows) == nodes : +List<G.State>},
  checked: {Bank.check(rows, R.Atlas{nodes}) == True{} : Bool}) ->
  {Bank.closed(rows) == True{} : Bool}:
  %Equal.sym(+List<G.State>, Bank.starts(rows), nodes, starts) : {Bank.check(rows, R.Atlas{_}) == True{} : Bool}
  checked

def align_entry(+rows: +List<Bank.Row>, +nodes: +List<G.State>, +entry: R.ReturnTree,
  starts: {Bank.starts(rows) == nodes : +List<G.State>},
  accepted: {R.check(entry, R.Atlas{nodes}, G.init()) == True{} : Bool}) ->
  {R.check(entry, R.Atlas{Bank.starts(rows)}, G.init()) == True{} : Bool}:
  %Equal.sym(+List<G.State>, Bank.starts(rows), nodes, starts) : {R.check(entry, R.Atlas{_}, G.init()) == True{} : Bool}
  accepted

def repeat_bank(+nodes: +List<G.State>, bank: CheckedRows(nodes, R.Atlas{nodes}),
  initial: Entry(R.Atlas{nodes})) -> InfinitePlay():
  (+rows, +starts, closed) = bank
  (+entry, accepted) = initial
  (rows, entry, pieces => Verified.run_closed(pieces, rows, entry, G.init(),
    align_check(rows, nodes, starts, closed), align_entry(rows, nodes, entry, starts, accepted)))

# One bank and entry work for every finite prefix of a legal draw sequence.
def from_renewals(+nodes: +List<G.State>, renewals: Renewals(nodes, R.Atlas{nodes}),
  initial: Entry(R.Atlas{nodes})) -> InfinitePlay():
  repeat_bank(nodes, assemble(nodes, R.Atlas{nodes}, renewals), initial)
