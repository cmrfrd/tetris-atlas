import Base
import ./Game.bend as G
import ./ReturnSearch.bend as S

# Each lane resumes the ordered OR search for one possible first piece.
# The tried count covers first placements only. Subtrees run the original solver.
type Lane is Data:
  Active{fuel: Nat, choices: +List<S.Placement>, tried: Nat}
  LaneDone{answer: S.Answer, tried: Nat}

def lane_draw(fuel: Nat, piece: G.Piece, drawn: Maybe<&2, G.Turn>) -> Lane:
  match drawn:
    case None{}: LaneDone{S.Edge{S.dummy()}, 0n}
    case Some{turn}: Active{fuel, S.unique_placements(turn, piece), 0n}

def lane(+piece: G.Piece, fuel: Nat, state: G.State) -> Lane:
  match fuel:
    case 2n+more:
      lane_draw(more, piece, G.draw(state, piece))
    case _: LaneDone{S.Missing{}, 0n}

def after_move(answer: S.Answer, fuel: Nat, choices: +List<S.Placement>, tried: Nat) -> Lane:
  match answer:
    case S.Edge{edge}: LaneDone{S.Edge{edge}, tried}
    case _: Active{fuel, choices, tried}

def lane_batch(steps: Nat, current: Lane) -> Lane:
  match steps current:
    case 0n _: current
    case 1n+more LaneDone{answer, tried}: LaneDone{answer, tried}
    case 1n+more Active{0n, choices, tried}: LaneDone{S.Missing{}, tried}
    case 1n+more Active{1n, choices, tried}: LaneDone{S.Missing{}, tried}
    case 1n+more Active{2n+ +fuel, Nil{}, tried}: LaneDone{S.Missing{}, tried}
    case 1n+more Active{2n+ +fuel, Con{S.Placement{move, +state, lines}, rest}, tried}:
      # Moves spends one unit before Node/Wrap and two before the next
      # candidate. This is the same budget as S.solve's Moves/Fallback.
      lane_batch(more, after_move(
        S.solve(1n+fuel, S.Wrap{move, state,
          S.solve(1n+fuel, S.Node{state, True{}, Nat.sub(S.placement_cap(), 1n)})}),
        fuel, rest, 1n+tried))

type Root is Data:
  Root{o: Lane, i: Lane, s: Lane, z: Lane, t: Lane, l: Lane, j: Lane}

def start(+fuel: Nat, +state: G.State) -> Root:
  Root{lane(G.O{}, fuel, state), lane(G.I{}, fuel, state), lane(G.S{}, fuel, state),
    lane(G.Z{}, fuel, state), lane(G.T{}, fuel, state), lane(G.L{}, fuel, state), lane(G.J{}, fuel, state)}

type PairOfLanes is Data:
  PairOfLanes{first: Lane, second: Lane}

def lane_pair(+steps: Nat, left: Lane, right: Lane) -> PairOfLanes:
  first second = lane_batch(steps, left) lane_batch(steps, right)
  PairOfLanes{first, second}

def join(oi: PairOfLanes, sz: PairOfLanes, tl: PairOfLanes, j: Lane) -> Root:
  PairOfLanes{o, i} = oi
  PairOfLanes{s, z} = sz
  PairOfLanes{t, l} = tl
  Root{o, i, s, z, t, l, j}

def batch(+steps: Nat, root: Root) -> Root:
  Root{o, i, s, z, t, l, j} = root
  oi sz = lane_pair(steps, o, i) lane_pair(steps, s, z)
  tl last = lane_pair(steps, t, l) lane_batch(steps, j)
  join(oi, sz, tl, last)

def answer(root: Root) -> Maybe<&2, S.Answer>:
  match root:
    case Root{LaneDone{o, oc}, LaneDone{i, ic}, LaneDone{s, sc}, LaneDone{z, zc}, LaneDone{t, tc}, LaneDone{l, lc}, LaneDone{j, jc}}:
      Some{S.assemble(o, i, s, z, t, l, j)}
    case _: None{}

def tried(lane: Lane) -> Nat:
  match lane:
    case Active{fuel, choices, count}: count
    case LaneDone{answer, count}: count

def pending(lane: Lane) -> Nat:
  match lane:
    case Active{fuel, choices, count}: List.length(&2, S.Placement, choices)
    case LaneDone{answer, count}: 0n

def status(lane: Lane) -> String:
  match lane:
    case Active{fuel, choices, count}: "open"
    case LaneDone{S.Edge{edge}, count}: "solved"
    case LaneDone{_, count}: "exhausted"

def total_tried(root: Root) -> Nat:
  Root{o, i, s, z, t, l, j} = root
  Nat.add(tried(o), Nat.add(tried(i), Nat.add(tried(s), Nat.add(tried(z),
    Nat.add(tried(t), Nat.add(tried(l), tried(j)))))))

def total_pending(root: Root) -> Nat:
  Root{o, i, s, z, t, l, j} = root
  Nat.add(pending(o), Nat.add(pending(i), Nat.add(pending(s), Nat.add(pending(z),
    Nat.add(pending(t), Nat.add(pending(l), pending(j)))))))

def branch_status(root: Root) -> String:
  Root{o, i, s, z, t, l, j} = root
  " O=" ++ status(o) ++ " I=" ++ status(i) ++ " S=" ++ status(s) ++
    " Z=" ++ status(z) ++ " T=" ++ status(t) ++ " L=" ++ status(l) ++ " J=" ++ status(j)
