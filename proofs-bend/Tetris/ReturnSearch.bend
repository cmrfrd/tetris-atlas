# Bounded low-band renewal experiment.
#
# The initial return target is the empty board. From that board, and later from
# each newly discovered return board, the environment selects the next available
# piece and only then the player selects a hard-drop placement. The chosen move
# sees the complete board, remaining bag mask, and current piece, never a future
# piece. Every completed successor must have height at most six. A branch can
# stop only after at least one move, at an exhausted-bag boundary with height at
# most one. Every such leaf board becomes a new root obligation. Closure is
# achieved only after all discovered roots have checked finite return programs
# whose choices agree whenever the same visible turn recurs.
#
# The cap is five complete bags per return episode: at most 35 placements from
# each root. `solve` also takes an independent structural work budget for move
# backtracking. Exhausting either budget means UNKNOWN, never an impossibility
# proof. The native experiment should split independent root or first-draw tasks
# into balanced Bend parallel calls, use bounded aggregate RSS and eight hours
# of wall time, and keep its search frontier in memory. A placement beam limits
# the player's choices for each revealed piece. Every legal draw is still
# required. A beam miss is UNKNOWN. It need not write chosen
# placements to disk. A positive claim still needs independent Bend replay of a
# compact policy/return certificate and an entry check from Game.init().

import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./Predecessor.bend as Pre
import ./Return.bend as R
import ./ReturnDag.bend as D
import ./ReturnBank.bend as Bank
import ./Equality.bend as E
import ./Occupancy.bend as O
import ./ReturnDeficit.bend as Deficit

def bag_cap() -> Nat:
  5n

def placement_cap() -> Nat:
  Nat.mul(7n, bag_cap())

def within(state: G.State) -> Bool:
  G.State{+board, remaining} = state
  Bool.and(P.node_valid(G.State{board, remaining}), Nat.is_le(G.height(O.rows(board)), 6n))

def low_if_empty(board: G.Board, exhausted: Bool) -> Bool:
  match exhausted:
    case False{}: False{}
    case True{}: Nat.is_le(G.height(O.rows(board)), 1n)

def low_boundary(state: G.State) -> Bool:
  G.State{board, remaining} = state
  low_if_empty(board, U32.is_zero(remaining))

def dummy() -> R.ReturnEdge:
  R.ReturnEdge{P.AtlasMove{G.R0{}, 10n}, G.State{G.empty(), 0}, R.Finish{}}

def rotation_id(rotation: G.Rotation) -> Nat:
  match rotation:
    case G.R0{}: 0n
    case G.R90{}: 1n
    case G.R180{}: 2n
    case G.R270{}: 3n

# A placement type is its exact successor for this particular visible turn,
# including the line count. Equivalent rotations/columns need only one witness.
type Placement is Data:
  Placement{move: P.AtlasMove, state: G.State, lines: Nat}

def same_result(state: G.State, lines: Nat, placement: Placement) -> Bool:
  Placement{move, other, count} = placement
  Bool.and(E.state_same(state, other), Nat.is_eq(lines, count))

def seen(+state: G.State, +lines: Nat, placements: +List<Placement>) -> Bool:
  match placements:
    case Nil{}: False{}
    case Con{head, rest}: Bool.or(same_result(state, lines, head), seen(state, lines, rest))

def keep(+move: P.AtlasMove, +state: G.State, +lines: Nat, placements: +List<Placement>,
  fresh: Bool) -> +List<Placement>:
  match fresh:
    case False{}: placements
    case True{}: Con{Placement{move, state, lines}, placements}

def admit(move: P.AtlasMove, +state: G.State, +lines: Nat, +placements: +List<Placement>,
  fits: Bool) -> +List<Placement>:
  match fits:
    case False{}: placements
    case True{}: keep(move, state, lines, placements, Bool.not(seen(state, lines, placements)))

def add_outcome(move: P.AtlasMove, outcome: G.Outcome, +placements: +List<Placement>) -> +List<Placement>:
  match outcome:
    case G.Invalid{}: placements
    case G.TopOut{}: placements
    case G.Played{+state, +lines}:
      admit(move, state, lines, placements, within(state))

# Reference fold for the direct rotation/column scan; their equality is proved.
def scan(moves: +List<P.AtlasMove>, +turn: G.Turn, placements: +List<Placement>) -> +List<Placement>:
  match moves:
    case Nil{}: placements
    case Con{+move, rest}:
      scan(rest, turn, add_outcome(move, P.play_move(turn, move), placements))

def scan_columns(count: Nat, +column: Nat, +rotation: G.Rotation, +turn: G.Turn,
  placements: +List<Placement>) -> +List<Placement>:
  match count:
    case 0n: placements
    case 1n+more:
      +move : P.AtlasMove = P.AtlasMove{rotation, column}
      scan_columns(more, 1n+column, rotation, turn,
        add_outcome(move, P.play_move(turn, move), placements))

def scan_rotations(rotations: +List<G.Rotation>, +piece: G.Piece, +turn: G.Turn,
  placements: +List<Placement>) -> +List<Placement>:
  match rotations:
    case Nil{}: placements
    case Con{+rotation, rest}:
      scan_rotations(rest, piece, turn,
        scan_columns(Pre.starts(G.shape(piece, rotation)), 0n, rotation, turn, placements))

def unique_placements(turn: G.Turn, +piece: G.Piece) -> +List<Placement>:
  scan_rotations(Pre.rotations(piece), piece, turn, [])

# On admitted boards the sum of column heights is at most 60. Pack the total
# holes and skyline into separate ranges, then use cleared lines to break ties.
def column_cost(+bits: U32) -> Nat:
  +height = G.height(bits)
  Nat.add(Nat.mul(Nat.sub(height, U32.popcount(bits)), 64n), height)

def board_cost(board: G.Board) -> Nat:
  G.Board{a,b,c,d,e,f,g,h,i,j} = board
  Nat.add(Nat.add(Nat.add(column_cost(a), column_cost(b)), Nat.add(column_cost(c), column_cost(d))),
    Nat.add(Nat.add(column_cost(e), column_cost(f)),
      Nat.add(Nat.add(column_cost(g), column_cost(h)), Nat.add(column_cost(i), column_cost(j)))))

type RankedPlacement is Data:
  Rank{placement: Placement, cost: Nat}

def rank(+placement: Placement) -> RankedPlacement:
  Placement{move, G.State{board, bag}, lines} = placement
  Rank{placement, Nat.add(Nat.mul(board_cost(board), 8n), Nat.sub(4n, lines))}

def before(left: RankedPlacement, right: RankedPlacement) -> Bool:
  Rank{a, cost_a} = left
  Rank{b, cost_b} = right
  Nat.is_lt(cost_a, cost_b)

def rank_branch(first: Bool, insert_here: Unit -> +List<RankedPlacement>,
  insert_later: Unit -> +List<RankedPlacement>) -> +List<RankedPlacement>:
  match first:
    case True{}: insert_here(Unit{})
    case False{}: insert_later(Unit{})

def insert_rank(width: Nat, +candidate: RankedPlacement, +beam: +List<RankedPlacement>) -> +List<RankedPlacement>:
  match width beam:
    case 0n _: []
    case 1n+room Nil{}: [candidate]
    case 1n+ +room Con{+head, +tail}:
      rank_branch(before(candidate, head),
        unit => Con{candidate, List.take(&2, RankedPlacement, beam, room)},
        unit => Con{head, insert_rank(room, candidate, tail)})

def rank_placements(+width: Nat, choices: +List<Placement>, beam: +List<RankedPlacement>) -> +List<RankedPlacement>:
  match choices:
    case Nil{}: beam
    case Con{head, tail}: rank_placements(width, tail, insert_rank(width, rank(head), beam))

def unrank(beam: +List<RankedPlacement>) -> +List<Placement>:
  match beam:
    case Nil{}: []
    case Con{Rank{placement, cost}, tail}: Con{placement, unrank(tail)}

# Width zero keeps canonical enumeration. Strict comparison is stable on ties.
def select(width: Nat, choices: +List<Placement>) -> +List<Placement>:
  match width:
    case 0n: choices
    case 1n+room: unrank(rank_placements(1n+room, choices, []))

# With only a few placements left, prefer rows closer to clearing. The base
# score is below 32768 for any admitted board of height at most six.
def with_gap(gap: Nat, ranked: RankedPlacement) -> RankedPlacement:
  Rank{placement, cost} = ranked
  Rank{placement, Nat.add(Nat.mul(gap, 32768n), cost)}

def gap_rank(+placement: Placement) -> RankedPlacement:
  Placement{move, G.State{+board, bag}, lines} = placement
  with_gap(Nat.sub(Nat.mul(10n, U32.popcount(O.rows(board))), Deficit.board_cells(board)), rank(placement))

def rank_gaps(+width: Nat, choices: +List<Placement>, beam: +List<RankedPlacement>) -> +List<RankedPlacement>:
  match choices:
    case Nil{}: beam
    case Con{head, tail}: rank_gaps(width, tail, insert_rank(width, gap_rank(head), beam))

def select_at(left: Nat, width: Nat, choices: +List<Placement>) -> +List<Placement>:
  match left width:
    case 2n 1n+more: unrank(rank_gaps(1n+more, choices, []))
    case 3n 1n+more: unrank(rank_gaps(1n+more, choices, []))
    case 4n 1n+more: unrank(rank_gaps(1n+more, choices, []))
    case 5n 1n+more: unrank(rank_gaps(1n+more, choices, []))
    case 6n 1n+more: unrank(rank_gaps(1n+more, choices, []))
    case _ _: select(width, choices)

def search_placements(width: Nat, turn: G.Turn, piece: G.Piece) -> +List<Placement>:
  select(width, unique_placements(turn, piece))

def search_placements_at(left: Nat, width: Nat, turn: G.Turn, piece: G.Piece) -> +List<Placement>:
  select_at(left, width, unique_placements(turn, piece))

# A Moves task needs one step to enter Node and two more to reach Finish.
# Skip generation when even the first candidate cannot get that far.
def draw_choices(fuel: Nat, beam: Nat, turn: G.Turn, piece: G.Piece, left: Nat) -> +List<Placement>:
  match fuel:
    case 3n+more: search_placements_at(left, beam, turn, piece)
    case _: []

def distinct(placements: +List<Placement>) -> Bool:
  match placements:
    case Nil{}: True{}
    case Con{Placement{move, +state, +lines}, +rest}:
      Bool.and(Bool.not(seen(state, lines, rest)), distinct(rest))

type Answer is Data:
  Missing{}
  Tree{value: R.ReturnTree}
  Edge{value: R.ReturnEdge}

type Work is Data:
  Node{state: G.State, started: Bool, left: Nat}
  Gate{state: G.State, ready: Bool, left: Nat}
  Drawn{piece: G.Piece, result: Maybe<&2, G.Turn>, left: Nat}
  Moves{choices: +List<Placement>, left: Nat}
  Wrap{move: P.AtlasMove, state: G.State, result: Answer}
  Fallback{choices: +List<Placement>, result: Answer, left: Nat}

def assemble(o: Answer, i: Answer, s: Answer, z: Answer, t: Answer, l: Answer, j: Answer) -> Answer:
  match o i s z t l j:
    case Edge{oe} Edge{ie} Edge{se} Edge{ze} Edge{te} Edge{le} Edge{je}:
      Tree{R.Respond{oe, ie, se, ze, te, le, je}}
    case _ _ _ _ _ _ _: Missing{}

def require_edge(answer: Answer, rest: R.ReturnEdge -> Answer) -> Answer:
  match answer:
    case Edge{edge}: rest(edge)
    case _: Missing{}

def assemble_draws(o: Unit -> Answer, i: Unit -> Answer, s: Unit -> Answer,
  z: Unit -> Answer, t: Unit -> Answer, l: Unit -> Answer, j: Unit -> Answer) -> Answer:
  require_edge(o(Unit{}), oe =>
    require_edge(i(Unit{}), ie =>
      require_edge(s(Unit{}), se =>
        require_edge(z(Unit{}), ze =>
          require_edge(t(Unit{}), te =>
            require_edge(l(Unit{}), le =>
              require_edge(j(Unit{}), je => Tree{R.Respond{oe, ie, se, ze, te, le, je}})))))))

# One safe recursive machine handles node, draw, and move work. Its first
# argument decreases on every call; `left` decreases only after a real play.
def solve(fuel: Nat, +beam: Nat, work: Work) -> Answer:
  match fuel work:
    case 0n _: Missing{}
    case 1n+more Node{+state, started, left}:
      solve(more, beam, Gate{state, Bool.and(started, low_boundary(state)), left})
    case 1n+more Gate{state, True{}, left}: Tree{R.Finish{}}
    case 1n+more Gate{state, False{}, 0n}: Missing{}
    case 1n+ +more Gate{+state, False{}, 1n+ +left}:
      assemble_draws(
        unit => solve(more, beam, Drawn{G.O{}, G.draw(state, G.O{}), 1n+left}),
        unit => solve(more, beam, Drawn{G.I{}, G.draw(state, G.I{}), 1n+left}),
        unit => solve(more, beam, Drawn{G.S{}, G.draw(state, G.S{}), 1n+left}),
        unit => solve(more, beam, Drawn{G.Z{}, G.draw(state, G.Z{}), 1n+left}),
        unit => solve(more, beam, Drawn{G.T{}, G.draw(state, G.T{}), 1n+left}),
        unit => solve(more, beam, Drawn{G.L{}, G.draw(state, G.L{}), 1n+left}),
        unit => solve(more, beam, Drawn{G.J{}, G.draw(state, G.J{}), 1n+left}))
    case 1n+more Drawn{piece, None{}, left}: Edge{dummy()}
    case 1n+ +more Drawn{piece, Some{turn}, +left}:
      solve(more, beam, Moves{draw_choices(more, beam, turn, piece, left), left})
    case 1n+more Moves{Nil{}, left}: Missing{}
    case 1n+more Moves{choices, 0n}: Missing{}
    case 1n+ +more Moves{Con{Placement{move, +state, lines}, rest}, 1n+ +left}:
      solve(more, beam, Fallback{rest,
        solve(more, beam, Wrap{move, state, solve(more, beam, Node{state, True{}, left})}), 1n+left})
    case 1n+more Wrap{move, state, Tree{tree}}:
      Edge{R.ReturnEdge{move, state, tree}}
    case 1n+more Wrap{move, state, _}: Missing{}
    case 1n+more Fallback{choices, Edge{edge}, left}: Edge{edge}
    case 1n+more Fallback{choices, _, left}:
      solve(more, beam, Moves{choices, left})

def root(fuel: Nat, state: G.State) -> Answer:
  solve(fuel, 0n, Node{state, False{}, placement_cap()})

type AnswerPair is Data:
  AnswerPair{first: Answer, second: Answer}

def pair_oi(+fuel: Nat, +state: G.State) -> AnswerPair:
  o i = solve(fuel, 0n, Drawn{G.O{}, G.draw(state, G.O{}), placement_cap()})
        solve(fuel, 0n, Drawn{G.I{}, G.draw(state, G.I{}), placement_cap()})
  AnswerPair{o, i}

def pair_sz(+fuel: Nat, +state: G.State) -> AnswerPair:
  s z = solve(fuel, 0n, Drawn{G.S{}, G.draw(state, G.S{}), placement_cap()})
        solve(fuel, 0n, Drawn{G.Z{}, G.draw(state, G.Z{}), placement_cap()})
  AnswerPair{s, z}

def pair_tl(+fuel: Nat, +state: G.State) -> AnswerPair:
  t l = solve(fuel, 0n, Drawn{G.T{}, G.draw(state, G.T{}), placement_cap()})
        solve(fuel, 0n, Drawn{G.L{}, G.draw(state, G.L{}), placement_cap()})
  AnswerPair{t, l}

def assemble_pairs(oi: AnswerPair, sz: AnswerPair, tl: AnswerPair, j: Answer) -> Answer:
  AnswerPair{o, i} = oi
  AnswerPair{s, z} = sz
  AnswerPair{t, l} = tl
  assemble(o, i, s, z, t, l, j)

# Only the seven independent first-piece obligations fork. Recursive search
# below each obligation is serial, limiting concurrent tree growth to four.
def root_parallel(fuel: Nat, +state: G.State) -> Answer:
  match fuel:
    case 0n: Missing{}
    case 1n+ +more:
      oi sz = pair_oi(more, state) pair_sz(more, state)
      tl j = pair_tl(more, state) solve(more, 0n, Drawn{G.J{}, G.draw(state, G.J{}), placement_cap()})
      assemble_pairs(oi, sz, tl, j)

# This checker is independent of the move-search decisions. It replays all
# piece branches with Return.check, including bag legality and exact successors.
# The separate height walk covers every stored edge, even unused dummy edges.
def edges_within(tree: R.ReturnTree) -> Bool:
  match tree:
    case R.Finish{}: True{}
    case R.Respond{R.ReturnEdge{om, +on, ot}, R.ReturnEdge{im, +inn, it},
                   R.ReturnEdge{sm, +sn, st}, R.ReturnEdge{zm, +zn, zt},
                   R.ReturnEdge{tm, +tn, tt}, R.ReturnEdge{lm, +ln, lt},
                   R.ReturnEdge{jm, +jn, jt}}:
      R.all(Bool.and(within(on), edges_within(ot)), Bool.and(within(inn), edges_within(it)),
        Bool.and(within(sn), edges_within(st)), Bool.and(within(zn), edges_within(zt)),
        Bool.and(within(tn), edges_within(tt)), Bool.and(within(ln), edges_within(lt)),
        Bool.and(within(jn), edges_within(jt)))

def accept(+tree: R.ReturnTree, +state: G.State) -> Bool:
  Bool.and(within(state), Bool.and(edges_within(tree),
    Bool.and(D.nonempty(tree), Bool.and(D.bounded(tree, placement_cap()),
      R.check(tree, R.Boundary{1n}, state)))))

type Discovery is Data:
  Discovery{known: +List<G.Board>, pending: +List<G.Board>}

def contains(+board: G.Board, boards: +List<G.Board>) -> Bool:
  match boards:
    case Nil{}: False{}
    case Con{head, tail}: Bool.or(E.board_same(board, head), contains(board, tail))

def discover_if(+board: G.Board, already: Bool, found: Discovery) -> Discovery:
  match already:
    case True{}: found
    case False{}:
      Discovery{known, pending} = found
      Discovery{Con{board, known}, Con{board, pending}}

def discover(+board: G.Board, +found: Discovery) -> Discovery:
  Discovery{+known, pending} = found
  discover_if(board, contains(board, known), Discovery{known, pending})

# The dummy unavailable-piece edge ends at empty and can only add an existing
# target. Collecting every leaf is a conservative superset of reachable leaves.
def leaves(tree: R.ReturnTree, state: G.State, found: Discovery) -> Discovery:
  match tree:
    case R.Finish{}:
      G.State{board, remaining} = state
      discover(board, found)
    case R.Respond{R.ReturnEdge{om, on, ot}, R.ReturnEdge{im, inn, it},
                   R.ReturnEdge{sm, sn, st}, R.ReturnEdge{zm, zn, zt},
                   R.ReturnEdge{tm, tn, tt}, R.ReturnEdge{lm, ln, lt},
                   R.ReturnEdge{jm, jn, jt}}:
      a = leaves(ot, on, found)
      b = leaves(it, inn, a)
      c = leaves(st, sn, b)
      d = leaves(zt, zn, c)
      e = leaves(tt, tn, d)
      f = leaves(lt, ln, e)
      leaves(jt, jn, f)

type RootWitness is Data:
  RootWitness{board: G.Board, tree: R.ReturnTree}

type ClosureWork is Data:
  Queue{pending: +List<G.Board>, known: +List<G.Board>, done: +List<RootWitness>}
  Got{board: G.Board, pending: +List<G.Board>, known: +List<G.Board>,
      done: +List<RootWitness>, answer: Answer}
  Checked{board: G.Board, pending: +List<G.Board>, known: +List<G.Board>,
          done: +List<RootWitness>, tree: R.ReturnTree, accepted: Bool}

type Closure is Data:
  Unknown{}
  Candidate{roots: +List<RootWitness>}

def enqueue(board: G.Board, tree: R.ReturnTree, done: +List<RootWitness>, found: Discovery) -> ClosureWork:
  Discovery{known, pending} = found
  Queue{pending, known, Con{RootWitness{board, tree}, done}}

# A target is scheduled once, when first discovered. Positive closure must
# separately pass the whole-family checker below; exhaustion is UNKNOWN.
def close(work_left: Nat, +search_fuel: Nat, work: ClosureWork) -> Closure:
  match work_left work:
    case 0n _: Unknown{}
    case 1n+more Queue{Nil{}, known, done}: Candidate{done}
    case 1n+more Queue{Con{+board, rest}, known, done}:
      close(more, search_fuel, Got{board, rest, known, done,
        root_parallel(search_fuel, G.State{board, 0})})
    case 1n+more Got{board, pending, known, done, Missing{}}: Unknown{}
    case 1n+more Got{board, pending, known, done, Edge{edge}}: Unknown{}
    case 1n+more Got{+board, pending, known, done, Tree{+tree}}:
      close(more, search_fuel, Checked{board, pending, known, done, tree,
        accept(tree, G.State{board, 0})})
    case 1n+more Checked{board, pending, known, done, tree, False{}}: Unknown{}
    case 1n+more Checked{+board, pending, known, done, +tree, True{}}:
      close(more, search_fuel, enqueue(board, tree, done,
        leaves(tree, G.State{board, 0}, Discovery{known, pending})))

def start(search_fuel: Nat) -> Closure:
  close(4096n, search_fuel, Queue{[G.empty()], [G.empty()], []})

def root_rows(roots: +List<RootWitness>) -> +List<Bank.Row>:
  match roots:
    case Nil{}: []
    case Con{RootWitness{board, tree}, rest}:
      Con{Bank.Row{G.State{board, 0}, tree}, root_rows(rest)}

def root_target(roots: +List<RootWitness>) -> R.ReturnTarget:
  R.Atlas{Bank.starts(root_rows(roots))}

def low_roots(roots: +List<RootWitness>) -> Bool:
  match roots:
    case Nil{}: True{}
    case Con{RootWitness{board, tree}, rest}:
      Bool.and(low_boundary(G.State{board, 0}), low_roots(rest))

def inside_envelope(+tree: R.ReturnTree, state: G.State) -> Bool:
  Bool.and(within(state), Bool.and(edges_within(tree), D.bounded(tree, placement_cap())))

# The bank replay checks membership at each reachable leaf. Root admission
# makes every member of that target an exhausted board of height at most one.
def check_roots(roots: +List<RootWitness>, +goal: R.ReturnTarget) -> Bool:
  match roots:
    case Nil{}: True{}
    case Con{RootWitness{+board, +tree}, rest}:
      +state : G.State = G.State{board, 0}
      Bool.and(low_boundary(state), Bool.and(inside_envelope(tree, state),
        Bool.and(Bank.check_row(tree, goal, state), check_roots(rest, goal))))

def entry_tree(roots: +List<RootWitness>) -> R.ReturnTree:
  Bank.lookup(root_rows(roots), G.State{G.empty(), 0})

def entry(+roots: +List<RootWitness>) -> Bool:
  +tree = entry_tree(roots)
  Bool.and(inside_envelope(tree, G.init()), Bank.check_row(tree, root_target(roots), G.init()))

type Choice is Data:
  Choice{turn: G.Turn, move: P.AtlasMove}

def add_choice(drawn: Maybe<&2, G.Turn>, move: P.AtlasMove, choices: +List<Choice>) -> +List<Choice>:
  match drawn:
    case None{}: choices
    case Some{turn}: Con{Choice{turn, move}, choices}

def choices(tree: R.ReturnTree, +state: G.State, prior: +List<Choice>) -> +List<Choice>:
  match tree:
    case R.Finish{}: prior
    case R.Respond{R.ReturnEdge{om, on, ot}, R.ReturnEdge{im, inn, it},
                   R.ReturnEdge{sm, sn, st}, R.ReturnEdge{zm, zn, zt},
                   R.ReturnEdge{tm, tn, tt}, R.ReturnEdge{lm, ln, lt},
                   R.ReturnEdge{jm, jn, jt}}:
      a = add_choice(G.draw(state, G.O{}), om, choices(ot, on, prior))
      b = add_choice(G.draw(state, G.I{}), im, choices(it, inn, a))
      c = add_choice(G.draw(state, G.S{}), sm, choices(st, sn, b))
      d = add_choice(G.draw(state, G.Z{}), zm, choices(zt, zn, c))
      e = add_choice(G.draw(state, G.T{}), tm, choices(tt, tn, d))
      f = add_choice(G.draw(state, G.L{}), lm, choices(lt, ln, e))
      add_choice(G.draw(state, G.J{}), jm, choices(jt, jn, f))

def all_choices(roots: +List<RootWitness>, prior: +List<Choice>) -> +List<Choice>:
  match roots:
    case Nil{}: prior
    case Con{RootWitness{board, tree}, rest}:
      all_choices(rest, choices(tree, G.State{board, 0}, prior))

def same_move(left: P.AtlasMove, right: P.AtlasMove) -> Bool:
  P.AtlasMove{a, ac} = left
  P.AtlasMove{b, bc} = right
  Bool.and(Nat.is_eq(rotation_id(a), rotation_id(b)), Nat.is_eq(ac, bc))

def compatible(left: Choice, right: Choice) -> Bool:
  Choice{turn, move} = left
  Choice{other, chosen} = right
  Bool.or(Bool.not(P.turn_same(turn, other)), same_move(move, chosen))

def compatible_with(+head: Choice, tail: +List<Choice>) -> Bool:
  match tail:
    case Nil{}: True{}
    case Con{other, rest}: Bool.and(compatible(head, other), compatible_with(head, rest))

def consistent(choices: +List<Choice>) -> Bool:
  match choices:
    case Nil{}: True{}
    case Con{head, +rest}: Bool.and(compatible_with(head, rest), consistent(rest))

# This is the only success gate. It recomputes the return claims from roots and
# checks one global state/current-piece placement map across all root programs.
def verified(result: Closure) -> Bool:
  match result:
    case Unknown{}: False{}
    case Candidate{+roots}:
      Bool.and(entry(roots), Bool.and(check_roots(roots, root_target(roots)),
        consistent(all_choices(roots, []))))
