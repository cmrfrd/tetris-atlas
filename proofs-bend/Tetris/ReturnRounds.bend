import Base
import ./Game.bend as G
import ./ReturnSearch.bend as S

# Each lane resumes the ordered OR search for one possible first piece.
# The tried count covers first placements only. Subtrees run the original solver.
type Lane is Data:
  Active{fuel: Nat, choices: +List<S.Placement>, tried: Nat}
  LaneDone{answer: S.Answer, tried: Nat}

def lane_draw(+fuel: Nat, beam: Nat, piece: G.Piece, drawn: Maybe<&2, G.Turn>) -> Lane:
  match drawn:
    case None{}: LaneDone{S.Edge{S.dummy()}, 0n}
    case Some{turn}: Active{fuel, S.draw_choices(fuel, beam, turn, piece, S.placement_cap()), 0n}

def lane(+piece: G.Piece, fuel: Nat, beam: Nat, state: G.State) -> Lane:
  match fuel:
    case 2n+more:
      lane_draw(more, beam, piece, G.draw(state, piece))
    case _: LaneDone{S.Missing{}, 0n}

def after_move(answer: S.Answer, fuel: Nat, choices: +List<S.Placement>, tried: Nat) -> Lane:
  match answer:
    case S.Edge{edge}: LaneDone{S.Edge{edge}, tried}
    case _: Active{fuel, choices, tried}

def lane_batch(steps: Nat, +beam: Nat, current: Lane) -> Lane:
  match steps current:
    case 0n _: current
    case 1n+more LaneDone{answer, tried}: LaneDone{answer, tried}
    case 1n+more Active{0n, choices, tried}: LaneDone{S.Missing{}, tried}
    case 1n+more Active{1n, choices, tried}: LaneDone{S.Missing{}, tried}
    case 1n+more Active{2n+ +fuel, Nil{}, tried}: LaneDone{S.Missing{}, tried}
    case 1n+more Active{2n+ +fuel, Con{S.Placement{move, +state, lines}, rest}, tried}:
      # Moves spends one unit before Node/Wrap and two before the next
      # candidate. This is the same budget as S.solve's Moves/Fallback.
      lane_batch(more, beam, after_move(
        S.solve(1n+fuel, beam, S.Wrap{move, state,
          S.solve(1n+fuel, beam, S.Node{state, True{}, Nat.sub(S.placement_cap(), 1n)})}),
        fuel, rest, 1n+tried))

def join_prefix(first: Lane, suffix: Lane) -> Lane:
  match first:
    case LaneDone{answer, tried}: LaneDone{answer, tried}
    case Active{fuel, choices, tried}: suffix

# Try the latter two placements speculatively, at the same fuel they would
# have after two failures. The first half always owns an earlier success.
def split_four(+beam: Nat, current: Lane) -> Lane:
  match current:
    case Active{6n+ +fuel, Con{+a, Con{+b, Con{+c, +rest}}}, +tried}:
      first second = lane_batch(2n, beam, Active{6n+fuel, Con{a, Con{b, Con{c, rest}}}, tried})
        lane_batch(2n, beam, Active{2n+fuel, Con{c, rest}, 2n+tried})
      join_prefix(first, second)
    case _: lane_batch(4n, beam, current)

type Root is Data:
  Root{o: Lane, i: Lane, s: Lane, z: Lane, t: Lane, l: Lane, j: Lane}

def start(+fuel: Nat, +beam: Nat, +state: G.State) -> Root:
  Root{lane(G.O{}, fuel, beam, state), lane(G.I{}, fuel, beam, state), lane(G.S{}, fuel, beam, state),
    lane(G.Z{}, fuel, beam, state), lane(G.T{}, fuel, beam, state), lane(G.L{}, fuel, beam, state), lane(G.J{}, fuel, beam, state)}

def select_t(split: Bool, +steps: Nat, beam: Nat, lane: Lane) -> Lane:
  match split steps:
    case True{} 4n: split_four(beam, lane)
    case _ _: lane_batch(steps, beam, lane)

# Dispatch every first-draw lane before joining any of them.
def batch(split: Bool, +steps: Nat, +beam: Nat, root: Root) -> Root:
  Root{o, i, s, z, t, l, j} = root
  next_o next_i next_s next_z next_t next_l next_j =
    lane_batch(steps, beam, o) lane_batch(steps, beam, i)
    lane_batch(steps, beam, s) lane_batch(steps, beam, z)
    select_t(split, steps, beam, t) lane_batch(steps, beam, l)
    lane_batch(steps, beam, j)
  Root{next_o, next_i, next_s, next_z, next_t, next_l, next_j}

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
