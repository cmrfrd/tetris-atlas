# Resumable diagnostic evaluator. The timed renewal binary does not import it.
# A slice counts evaluator steps separately from structural search fuel.
import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./Predecessor.bend as Pre
import ./Return.bend as R
import ./ReturnDeficit.bend as Deficit
import ./ReturnSearch.bend as S
import ./State.bend as State

type Scan is Data:
  Scan{placements: +List<S.Placement>, generated: Nat, in_band: Nat}

def scan_played(move: P.AtlasMove, state: G.State, lines: Nat, placements: +List<S.Placement>,
  generated: Nat, +in_band: Nat, fits: Bool) -> Scan:
  match fits:
    case False{}: Scan{placements, generated, in_band}
    case True{}: Scan{S.admit(move, state, lines, placements, True{}), generated, 1n+in_band}

def scan_one(move: P.AtlasMove, result: G.Outcome, prior: Scan) -> Scan:
  match result prior:
    case G.Played{+state, lines} Scan{placements, generated, in_band}:
      scan_played(move, state, lines, placements, 1n+generated, in_band, S.within(state))
    case _ Scan{placements, generated, in_band}: Scan{placements, 1n+generated, in_band}

# List-based reference for checking the direct scan and its funnel counts.
def scan(+turn: G.Turn, moves: +List<P.AtlasMove>, counts: Scan) -> Scan:
  match moves:
    case Nil{}: counts
    case Con{+move, tail}: scan(turn, tail, scan_one(move, P.play_move(turn, move), counts))

def scan_columns(count: Nat, +column: Nat, +rotation: G.Rotation, +turn: G.Turn, counts: Scan) -> Scan:
  match count:
    case 0n: counts
    case 1n+more:
      +move : P.AtlasMove = P.AtlasMove{rotation, column}
      scan_columns(more, 1n+column, rotation, turn, scan_one(move, P.play_move(turn, move), counts))

def scan_rotations(rotations: +List<G.Rotation>, +piece: G.Piece, +turn: G.Turn, counts: Scan) -> Scan:
  match rotations:
    case Nil{}: counts
    case Con{+rotation, rest}:
      scan_rotations(rest, piece, turn,
        scan_columns(Pre.starts(G.shape(piece, rotation)), 0n, rotation, turn, counts))

def scan_turn(+piece: G.Piece, turn: G.Turn) -> Scan:
  scan_rotations(Pre.rotations(piece), piece, turn, Scan{[], 0n, 0n})

def select(width: Nat, choices: +List<S.Placement>) -> +List<S.Placement>:
  S.select(width, choices)

def reaches_target(placement: S.Placement) -> Bool:
  S.Placement{move, state, lines} = placement
  S.low_boundary(state)

def has_target(choices: +List<S.Placement>) -> Bool:
  match choices:
    case Nil{}: False{}
    case Con{head, tail}: Bool.or(reaches_target(head), has_target(tail))

# Where a metric occurred, in placements left and the actual seven-bit bag.
type Position is Data:
  Pos{left: Nat, bag: U32}

type Sample is Data:
  Sample{fuel: Nat, turn: G.Turn, piece: G.Piece, left: Nat}

type Reason is Data:
  Visited{}
  Expanded{}
  Returned{}
  FuelCut{}
  HorizonCut{}
  NoMove{}
  BeamFailed{}
  DrawFailed{}
  Scanned{}
  CompletedPlacement{}
  RankSkipped{}
  RowDeficit{}

type Observation is Data:
  Quiet{}
  At{position: Position, reason: Reason}
  Played{position: Position}
  Generated{generated: Nat, in_band: Nat, distinct: Nat, retained: Nat, sample: Sample, reason: Reason}

type Frame is Data:
  Draws{fuel: Nat, state: G.State, left: Nat, todo: +List<G.Piece>, edges: +List<R.ReturnEdge>}
  MoveFrame{fuel: Nat, move: P.AtlasMove, state: G.State, rest: +List<S.Placement>, at: Position}

type Machine is Data:
  Eval{fuel: Nat, work: S.Work, at: Position, retried: Bool, stack: +List<Frame>}
  Reply{answer: S.Answer, stack: +List<Frame>}
  Finished{answer: S.Answer}

def state_pos(state: G.State, left: Nat) -> Position:
  G.State{board, bag} = state
  Pos{left, bag}

def reply_now(answer: S.Answer, stack: +List<Frame>, event: Observation) -> Machine & Observation:
  (Reply{answer, stack}, event)

def join(edges: +List<R.ReturnEdge>) -> S.Answer:
  match edges:
    case [j,l,t,z,s,i,o]: S.Tree{R.Respond{o,i,s,z,t,l,j}}
    case _: S.Missing{}

def draw_work(+fuel: Nat, +state: G.State, +left: Nat, +piece: G.Piece, draw: Maybe<&2, G.Turn>,
  todo: +List<G.Piece>, edges: +List<R.ReturnEdge>, stack: +List<Frame>, skip: Unit -> Machine) -> Machine:
  match draw:
    case None{}: skip(Unit{})
    case Some{turn}: Eval{fuel, S.Drawn{piece, Some{turn}, left}, state_pos(state, left), False{},
      Con{Draws{fuel, state, left, todo, edges}, stack}}

def next_draw(+fuel: Nat, +state: G.State, +left: Nat, todo: +List<G.Piece>,
  +edges: +List<R.ReturnEdge>, +stack: +List<Frame>) -> Machine:
  match fuel todo:
    case _ Nil{}: Reply{join(edges), stack}
    case 0n Con{+piece, tail}:
      Eval{0n, S.Drawn{piece, G.draw(state, piece), left}, state_pos(state, left), False{},
        Con{Draws{0n, state, left, tail, edges}, stack}}
    case 1n+ +more Con{+piece, +tail}:
      draw_work(1n+more, state, left, piece, G.draw(state, piece), tail, edges, stack,
        unit => next_draw(1n+more, state, left, tail, Con{S.dummy(), edges}, stack))

def choices_ready(+fuel: Nat, beam: Nat, +turn: G.Turn, +piece: G.Piece, +left: Nat,
  stack: +List<Frame>, counts: Scan) -> Machine & Observation:
  match turn counts:
    case G.Turn{board, +bag, actual} Scan{+all, generated, in_band}:
      +choices = S.select_at(left, beam, all)
      (Eval{fuel, S.Moves{choices, left}, Pos{left, bag}, False{}, stack},
        Generated{generated, in_band, List.length(&2, S.Placement, all),
          List.length(&2, S.Placement, choices), Sample{fuel, G.Turn{board, bag, actual}, piece, left}, Scanned{}})

def final_choices(has_return: Bool, +fuel: Nat, beam: Nat, +turn: G.Turn, +piece: G.Piece,
  stack: +List<Frame>, counts: Scan) -> Machine & Observation:
  match has_return counts:
    case False{} Scan{all, generated, in_band}:
      reply_now(S.Missing{}, stack, Generated{generated, in_band, List.length(&2, S.Placement, all),
        0n, Sample{fuel, turn, piece, 1n}, RankSkipped{}})
    case True{} _: choices_ready(fuel, beam, turn, piece, 1n, stack, counts)

def final_scan(fuel: Nat, beam: Nat, turn: G.Turn, piece: G.Piece,
  stack: +List<Frame>, counts: Scan) -> Machine & Observation:
  Scan{+all, generated, in_band} = counts
  final_choices(has_target(all), fuel, beam, turn, piece, stack, Scan{all, generated, in_band})

def validate_target(low: Bool, state: G.State) -> Bool:
  match low:
    case True{}: S.within(state)
    case False{}: False{}

def outcome_hits(outcome: G.Outcome) -> Bool:
  match outcome:
    case G.Played{+state, lines}: validate_target(S.low_boundary(state), state)
    case _: False{}

def target_columns(count: Nat, +column: Nat, +rotation: G.Rotation, +turn: G.Turn, found: Bool) -> Bool:
  match count found:
    case _ True{}: True{}
    case 0n False{}: False{}
    case 1n+more False{}:
      target_columns(more, 1n+column, rotation, turn, outcome_hits(P.play_move(turn, P.AtlasMove{rotation, column})))

def target_rotations(rotations: +List<G.Rotation>, +piece: G.Piece, +turn: G.Turn, found: Bool) -> Bool:
  match rotations found:
    case _ True{}: True{}
    case Nil{} False{}: False{}
    case Con{+rotation, rest} False{}:
      target_rotations(rest, piece, turn, target_columns(Pre.starts(G.shape(piece, rotation)), 0n, rotation, turn, False{}))

def plays_to_target(+piece: G.Piece, turn: G.Turn) -> Bool:
  target_rotations(Pre.rotations(piece), piece, turn, False{})

def terminal_probe(hit: Bool, fuel: Nat, beam: Nat, +turn: G.Turn, +piece: G.Piece,
  stack: +List<Frame>) -> Machine & Observation:
  match hit turn:
    case False{} G.Turn{board, bag, actual}: reply_now(S.Missing{}, stack, At{Pos{1n, bag}, RankSkipped{}})
    case True{} _: final_scan(fuel, beam, turn, piece, stack, scan_turn(piece, turn))

def final_generate(reject: Bool, +fuel: Nat, beam: Nat, +turn: G.Turn, +piece: G.Piece,
  stack: +List<Frame>) -> Machine & Observation:
  match reject turn:
    case True{} G.Turn{board, bag, actual}:
      reply_now(S.Missing{}, stack, At{Pos{1n, bag}, RowDeficit{}})
    case False{} _:
      terminal_probe(plays_to_target(piece, turn), fuel, beam, turn, piece, stack)

def generate(+fuel: Nat, beam: Nat, +turn: G.Turn, +piece: G.Piece, left: Nat,
  at: Position, stack: +List<Frame>) -> Machine & Observation:
  match fuel left:
    case 3n+more 1n: final_generate(Deficit.impossible(State.turn_board(turn)), 3n+more, beam, turn, piece, stack)
    case 3n+more _: choices_ready(3n+more, beam, turn, piece, left, stack, scan_turn(piece, turn))
    case _ _: reply_now(S.Missing{}, stack, At{at, FuelCut{}})

def stop_move(at: Position, retried: Bool, stack: +List<Frame>) -> Machine & Observation:
  match retried:
    case False{}: reply_now(S.Missing{}, stack, At{at, NoMove{}})
    case True{}: reply_now(S.Missing{}, stack, At{at, BeamFailed{}})

def resume_move(fuel: Nat, +answer: S.Answer, rest: +List<S.Placement>,
  +at: Position, stack: +List<Frame>) -> Machine & Observation:
  match fuel answer at:
    case 0n _ _: reply_now(S.Missing{}, stack, At{at, FuelCut{}})
    case 1n+more S.Edge{edge} _: reply_now(S.Edge{edge}, stack, At{at, CompletedPlacement{}})
    case 1n+more _ Pos{+left, bag}:
      (Eval{more, S.Moves{rest, left}, Pos{left, bag}, True{}, stack}, Quiet{})

def resume_draw(+fuel: Nat, +state: G.State, +left: Nat, todo: +List<G.Piece>,
  edges: +List<R.ReturnEdge>, answer: S.Answer, stack: +List<Frame>) -> Machine & Observation:
  match answer:
    case S.Edge{edge}: (next_draw(fuel, state, left, todo, Con{edge, edges}, stack), Quiet{})
    case _: reply_now(S.Missing{}, stack, At{state_pos(state, left), DrawFailed{}})

def step(+beam: Nat, machine: Machine) -> Machine & Observation:
  match machine:
    case Finished{answer}: (Finished{answer}, Quiet{})
    case Eval{0n, work, at, retried, stack}: reply_now(S.Missing{}, stack, At{at, FuelCut{}})
    case Eval{1n+fuel, S.Node{+state, started, +left}, at, retried, stack}:
      +here = state_pos(state, left)
      (Eval{fuel, S.Gate{state, Bool.and(started, S.low_boundary(state)), left}, here, False{}, stack},
        At{here, Visited{}})
    case Eval{1n+fuel, S.Gate{state, True{}, left}, at, retried, stack}:
      reply_now(S.Tree{R.Finish{}}, stack, At{at, Returned{}})
    case Eval{1n+fuel, S.Gate{state, False{}, 0n}, at, retried, stack}:
      reply_now(S.Missing{}, stack, At{at, HorizonCut{}})
    case Eval{1n+fuel, S.Gate{state, False{}, 1n+left}, at, retried, stack}:
      (next_draw(fuel, state, 1n+left, [G.O{}, G.I{}, G.S{}, G.Z{}, G.T{}, G.L{}, G.J{}], [], stack),
        At{at, Expanded{}})
    case Eval{1n+fuel, S.Drawn{piece, None{}, left}, at, retried, stack}:
      reply_now(S.Edge{S.dummy()}, stack, Quiet{})
    case Eval{1n+fuel, S.Drawn{piece, Some{turn}, left}, at, retried, stack}:
      generate(fuel, beam, turn, piece, left, at, stack)
    case Eval{1n+fuel, S.Moves{Nil{}, left}, at, retried, stack}:
      stop_move(at, retried, stack)
    case Eval{1n+fuel, S.Moves{choices, 0n}, at, retried, stack}:
      reply_now(S.Missing{}, stack, At{at, HorizonCut{}})
    case Eval{1n+ +fuel, S.Moves{Con{S.Placement{move, +state, lines}, rest}, 1n+ +left}, at, retried, stack}:
      +next = state_pos(state, left)
      (Eval{fuel, S.Node{state, True{}, left}, next, False{},
        Con{MoveFrame{fuel, move, state, rest, at}, stack}}, Played{next})
    case Eval{1n+fuel, S.Wrap{move, state, answer}, at, retried, stack}:
      reply_now(S.solve(1n+fuel, beam, S.Wrap{move, state, answer}), stack, Quiet{})
    case Eval{1n+fuel, S.Fallback{rest, answer, left}, at, retried, stack}:
      resume_move(1n+fuel, answer, rest, at, stack)
    case Reply{answer, Nil{}}: (Finished{answer}, Quiet{})
    case Reply{answer, Con{Draws{fuel, state, left, todo, edges}, stack}}:
      resume_draw(fuel, state, left, todo, edges, answer, stack)
    case Reply{answer, Con{MoveFrame{+fuel, move, state, rest, at}, stack}}:
      resume_move(fuel, S.solve(fuel, beam, S.Wrap{move, state, answer}), rest, at, stack)

def bag_number(left: Nat) -> Nat:
  Nat.div(Nat.sub(S.placement_cap(), left), 7n)

def reason_id(reason: Reason) -> Nat:
  match reason:
    case Visited{}: 0n
    case Expanded{}: 1n
    case Returned{}: 2n
    case FuelCut{}: 3n
    case HorizonCut{}: 4n
    case NoMove{}: 5n
    case BeamFailed{}: 6n
    case DrawFailed{}: 7n
    case Scanned{}: 8n
    case CompletedPlacement{}: 9n
    case RankSkipped{}: 10n
    case RowDeficit{}: 11n

def bucket(position: Position, reason: Reason) -> U32:
  Pos{left, bag} = position
  U32.from_nat(Nat.add(Nat.mul(128n, bag_number(left)),
    Nat.add(Nat.mul(16n, U32.popcount(U32.and(bag, 127))), reason_id(reason))))

def increment(index: U32, read: Array<Nat> & Nat) -> Array<Nat>:
  (table, count) = read
  Array.set(Nat, table, index, 1n+count)

def bump(+index: U32, table: Array<Nat>) -> Array<Nat>:
  increment(index, Array.get(Nat, table, index))

type Counts is Data:
  Counts{visited: Nat, expanded: Nat, tried: Nat, deepest_bag: Nat, boundaries: Nat, returns: Nat, completed: Nat}

type Funnel is Data:
  Funnel{generated: Nat, in_band: Nat, distinct: Nat, retained: Nat}

type Metrics is Type:
  Metrics{counts: Counts, funnel: Funnel, histogram: Array<Nat>, sample: Maybe<&2, Sample>}

def updated(+left: Nat, reason: Reason, counts: Counts) -> Counts:
  match reason counts:
    case Visited{} Counts{nodes, expanded, tried, deepest, boundaries, returns, completed}:
      Counts{1n+nodes, expanded, tried, Nat.max(deepest, bag_number(left)), boundaries, returns, completed}
    case Expanded{} Counts{nodes, expanded, tried, deepest, boundaries, returns, completed}:
      Counts{nodes, 1n+expanded, tried, deepest, boundaries, returns, completed}
    case Returned{} Counts{nodes, expanded, tried, deepest, boundaries, returns, completed}:
      Counts{nodes, expanded, tried, deepest, boundaries, 1n+returns, completed}
    case CompletedPlacement{} Counts{nodes, expanded, tried, deepest, boundaries, returns, completed}:
      Counts{nodes, expanded, tried, deepest, boundaries, returns, 1n+completed}
    case _ _: counts

def record_position(+position: Position, +reason: Reason, metrics: Metrics) -> Metrics:
  Pos{left, bag} = position
  Metrics{counts, funnel, histogram, sample} = metrics
  Metrics{updated(left, reason, counts), funnel, bump(bucket(position, reason), histogram), sample}

def sample_if(eligible: Bool, candidate: Sample) -> Maybe<&2, Sample>:
  match eligible:
    case True{}: Some{candidate}
    case False{}: None{}

def choose_sample(prior: Maybe<&2, Sample>, +candidate: Sample) -> Maybe<&2, Sample>:
  match prior candidate:
    case Some{saved} _: Some{saved}
    case None{} Sample{+fuel, turn, piece, left}:
      sample_if(Bool.and(Nat.is_le(12n, fuel), Nat.is_le(fuel, 24n)), Sample{fuel, turn, piece, left})

def sampled_position(sample: Sample) -> Position:
  Sample{fuel, G.Turn{board, bag, actual}, piece, left} = sample
  Pos{left, bag}

def boundary_total(exhausted: Bool, +total: Nat) -> Nat:
  match exhausted:
    case True{}: 1n+total
    case False{}: total

def record(event: Observation, metrics: Metrics) -> Metrics:
  match event metrics:
    case Quiet{} _: metrics
    case At{position, reason} _: record_position(position, reason, metrics)
    case Played{Pos{left, bag}} Metrics{Counts{visited, expanded, tried, deepest, boundaries, returns, completed}, funnel, histogram, sample}:
      Metrics{Counts{visited, expanded, 1n+tried, Nat.max(deepest, bag_number(left)),
        boundary_total(U32.is_zero(bag), boundaries), returns, completed}, funnel, histogram, sample}
    case Generated{gen, fit, distinct, kept, +candidate, reason} Metrics{counts, Funnel{g, f, d, k}, histogram, sample}:
      Metrics{counts, Funnel{Nat.add(g, gen), Nat.add(f, fit), Nat.add(d, distinct), Nat.add(k, kept)},
        bump(bucket(sampled_position(candidate), reason), histogram), choose_sample(sample, candidate)}

type Lane is Type:
  Lane{machine: Machine, metrics: Metrics}

def fresh(machine: Machine) -> Lane:
  Lane{machine, Metrics{Counts{0n,0n,0n,0n,0n,0n,0n}, Funnel{0n,0n,0n,0n}, Array.new(Nat, 11n, 0n), None{}}}

def opening(+piece: G.Piece, fuel: Nat, +state: G.State) -> Lane:
  match fuel:
    case 0n: fresh(Finished{S.Missing{}})
    case 1n+more: fresh(Eval{more, S.Drawn{piece, G.draw(state, piece), S.placement_cap()},
      state_pos(state, S.placement_cap()), False{}, []})

def capture(metrics: Metrics, pair: Machine & Observation) -> Lane:
  (machine, event) = pair
  Lane{machine, record(event, metrics)}

def advance(steps: Nat, +beam: Nat, lane: Lane) -> Lane:
  match steps lane:
    case 0n _: lane
    case 1n+more Lane{Finished{answer}, metrics}: Lane{Finished{answer}, metrics}
    case 1n+more Lane{machine, metrics}: advance(more, beam, capture(metrics, step(beam, machine)))

def result(machine: Machine) -> Maybe<&2, S.Answer>:
  match machine:
    case Finished{answer}: Some{answer}
    case _: None{}

# Report the current task or the innermost suspended continuation.
def fuel_left(machine: Machine) -> Maybe<&2, Nat>:
  match machine:
    case Eval{fuel, work, at, retried, stack}: Some{fuel}
    case Reply{answer, Con{Draws{fuel, state, left, todo, edges}, rest}}: Some{fuel}
    case Reply{answer, Con{MoveFrame{fuel, move, state, choices, at}, rest}}: Some{fuel}
    case _: None{}

def rank_choice(first: S.Answer, rank: Nat, later: Unit -> Maybe<&2, Nat>) -> Maybe<&2, Nat>:
  match first:
    case S.Edge{edge}: Some{rank}
    case _: later(Unit{})

def probe_rank(+beam: Nat, choices: +List<S.Placement>, fuel: Nat, left: Nat, +rank: Nat) -> Maybe<&2, Nat>:
  match choices fuel left:
    case Nil{} _ _: None{}
    case _ 0n _: None{}
    case _ 1n _: None{}
    case _ _ 0n: None{}
    case Con{S.Placement{move, +state, lines}, rest} 2n+ +more 1n+ +remaining:
      rank_choice(S.solve(1n+more, beam, S.Wrap{move, state,
        S.solve(1n+more, beam, S.Node{state, True{}, remaining})}), rank,
        unit => probe_rank(beam, rest, more, 1n+remaining, 1n+rank))

def wider(sample: Sample) -> Maybe<&2, Nat>:
  Sample{fuel, turn, piece, +left} = sample
  probe_rank(8n, S.search_placements_at(left, 8n, turn, piece), fuel, left, 1n)
