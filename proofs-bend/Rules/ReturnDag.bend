import Base
import ../Tetris/Game.bend as G
import ./Policy.bend as P
import ./Return.bend as R
import ./Equality.bend as E

# A postorder row: zero references are target leaves, positive references name
# earlier rows. The serialized host format supplies these same seven choices.
type DagEdge is Data:
  DagEdge{move: Nat, child: Nat}
type DagNode is Data:
  DagNode{id: Nat, depth: Nat, state: G.State,
    o: DagEdge, i: DagEdge, s: DagEdge, z: DagEdge, t: DagEdge, l: DagEdge, j: DagEdge}

def identity(node: DagNode) -> Nat:
  DagNode{id, depth, state, o, i, s, z, t, l, j} = node
  id

def origin(node: DagNode) -> G.State:
  DagNode{id, depth, state, o, i, s, z, t, l, j} = node
  state

def rank(node: DagNode) -> Nat:
  DagNode{id, depth, state, o, i, s, z, t, l, j} = node
  depth

def choose(found: Bool, head: DagNode, tail: Maybe<&2, DagNode>) -> Maybe<&2, DagNode>:
  match found:
    case True{}: Some{head}
    case False{}: tail

def lookup(+id: Nat, nodes: +List<DagNode>) -> Maybe<&2, DagNode>:
  match nodes:
    case Nil{}: None{}
    case Con{+head, tail}: choose(Nat.is_eq(id, identity(head)), head, lookup(id, tail))

# Rows are stored newest first, with consecutive positive identifiers.
def ordered(id: Nat, older: +List<DagNode>) -> Bool:
  match id older:
    case 0n _: False{}
    case 1n+p Nil{}: Nat.is_eq(p, 0n)
    case 1n+p Con{head, tail}: Nat.is_eq(p, identity(head))

def rotation(index: Nat) -> G.Rotation:
  match index:
    case 0n: G.R0{}
    case 1n: G.R90{}
    case 2n: G.R180{}
    case _: G.R270{}

def move(+code: Nat) -> P.AtlasMove:
  P.AtlasMove{rotation(Nat.div(code, 10n)), Nat.mod(code, 10n)}

def referenced(+depth: Nat, +state: G.State, found: Maybe<&2, DagNode>) -> Bool:
  match found:
    case None{}: False{}
    case Some{+node}: Bool.and(Nat.is_eq(rank(node), depth), E.state_same(origin(node), state))

def continuation(depth: Nat, ref: Nat, +state: G.State, older: +List<DagNode>, goal: R.ReturnTarget) -> Bool:
  match depth ref:
    case 1n 0n: R.check(R.Finish{}, goal, state)
    case 1n 1n+r: False{}
    case 1n+1n+p 1n+r: referenced(1n+p, state, lookup(1n+r, older))
    case _ _: False{}

def outcome(depth: Nat, ref: Nat, older: +List<DagNode>, goal: R.ReturnTarget, actual: G.Outcome) -> Bool:
  match actual:
    case G.Invalid{}: False{}
    case G.TopOut{}: False{}
    case G.Played{state, lines}: continuation(depth, ref, state, older, goal)

def edge(+depth: Nat, +choice: DagEdge, +older: +List<DagNode>, +goal: R.ReturnTarget, drawn: Maybe<&2, G.Turn>) -> Bool:
  match choice drawn:
    case DagEdge{code, ref} None{}: Bool.and(Nat.is_eq(code, 40n), Nat.is_eq(ref, 0n))
    case DagEdge{+code, ref} Some{turn}:
      Bool.and(Nat.is_lt(code, 40n), outcome(depth, ref, older, goal, P.play_move(turn, move(code))))

def local(node: DagNode, +older: +List<DagNode>, +goal: R.ReturnTarget) -> Bool:
  DagNode{id, +depth, +state, o, i, s, z, t, l, j} = node
  Bool.and(ordered(id, older), Bool.and(Nat.is_lt(0n, depth), Bool.and(P.node_valid(state), R.all(
    edge(depth, o, older, goal, G.draw(state, G.O{})),
    edge(depth, i, older, goal, G.draw(state, G.I{})),
    edge(depth, s, older, goal, G.draw(state, G.S{})),
    edge(depth, z, older, goal, G.draw(state, G.Z{})),
    edge(depth, t, older, goal, G.draw(state, G.T{})),
    edge(depth, l, older, goal, G.draw(state, G.L{})),
    edge(depth, j, older, goal, G.draw(state, G.J{}))))))

# This reference checker scans lists; the host's fixed-offset disk lookup is
# an unproved decoder/lookup implementation, not imported into this closure.
def check(nodes: +List<DagNode>, +goal: R.ReturnTarget) -> Bool:
  match nodes:
    case Nil{}: True{}
    case Con{head, +older}: Bool.and(local(head, older, goal), check(older, goal))

def root_matches(+state: G.State, +depth: Nat, found: Maybe<&2, DagNode>) -> Bool:
  match found:
    case None{}: False{}
    case Some{+node}: Bool.and(E.state_same(state, origin(node)), Nat.is_eq(depth, rank(node)))

def accepts(+nodes: +List<DagNode>, +goal: R.ReturnTarget, root: Nat, state: G.State, depth: Nat) -> Bool:
  Bool.and(check(nodes, goal), root_matches(state, depth, lookup(root, nodes)))

def nonempty(tree: R.ReturnTree) -> Bool:
  match tree:
    case R.Finish{}: False{}
    case R.Respond{o, i, s, z, t, l, j}: True{}

def bounded(tree: R.ReturnTree, +depth: Nat) -> Bool:
  match tree depth:
    case R.Finish{} _: True{}
    case R.Respond{o, i, s, z, t, l, j} 0n: False{}
    case R.Respond{R.ReturnEdge{om, on, ot}, R.ReturnEdge{im, inn, it}, R.ReturnEdge{sm, sn, st},
                   R.ReturnEdge{zm, zn, zt}, R.ReturnEdge{tm, tn, tt}, R.ReturnEdge{lm, ln, lt}, R.ReturnEdge{jm, jn, jt}} 1n+p:
      R.all(bounded(ot, p), bounded(it, p), bounded(st, p), bounded(zt, p), bounded(tt, p), bounded(lt, p), bounded(jt, p))

# Reusable proof data: a nonempty actual program with a finite structural bound.
def Program(+goal: R.ReturnTarget, +state: G.State, +depth: Nat) -> Data:
  Sigma<&2, &2, R.ReturnTree, tree =>
    Sigma<&2, &2, {R.check(tree, goal, state) == True{} : Bool}, _ =>
      Sigma<&2, &2, {nonempty(tree) == True{} : Bool}, _ => {bounded(tree, depth) == True{} : Bool}>>>

def Programs(nodes: +List<DagNode>, +goal: R.ReturnTarget) -> Data:
  match nodes:
    case Nil{}: Unit
    case Con{+head, older}: Sigma<&2, &2, Program(goal, origin(head), rank(head)), _ => Programs(older, goal)>

# A missing lookup supplies no certificate; edge checks separately reject it.
def Resolved(found: Maybe<&2, DagNode>, +goal: R.ReturnTarget) -> Data:
  match found:
    case None{}: Unit
    case Some{+node}: Program(goal, origin(node), rank(node))
