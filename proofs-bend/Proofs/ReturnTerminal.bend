import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as Pre
import ../Tetris/ReturnDeficit.bend as Deficit
import ../Tetris/ReturnSearch.bend as S
import ../Tetris/ReturnDiagnostics.bend as D
import ../Tetris/State.bend as State
import ./Arithmetic.bend as A
import ./ReturnDeficit.bend as DeficitProof
import ./ReturnDiagnostics.bend as DiagProof

def NoTarget(choices: +List<S.Placement>) -> Data:
  match choices:
    case Nil{}: Unit
    case Con{head, tail}: Sigma<&2, &2, {D.reaches_target(head) == False{} : Bool}, _ => NoTarget(tail)>

def or_left(+a: Bool, +b: Bool, missing: {Bool.or(a, b) == False{} : Bool}) ->
  {a == False{} : Bool}:
  match a:
    case False{}: {==}
    case True{}: missing

def or_right(+a: Bool, +b: Bool, missing: {Bool.or(a, b) == False{} : Bool}) ->
  {b == False{} : Bool}:
  match a:
    case False{}: missing
    case True{}: Empty.absurd({b == False{} : Bool}, A.false_true(Equal.sym(Bool, True{}, False{}, missing)))

def absent(+choices: +List<S.Placement>, +missing: {D.has_target(choices) == False{} : Bool}) -> NoTarget(choices):
  match choices:
    case Nil{}: Unit{}
    case Con{+head, +tail}:
      Tuple{or_left(D.reaches_target(head), D.has_target(tail), missing),
        absent(tail, or_right(D.reaches_target(head), D.has_target(tail), missing))}

def RankSafe(rank: S.RankedPlacement) -> Data:
  S.Rank{placement, cost} = rank
  {D.reaches_target(placement) == False{} : Bool}

def RankedSafe(beam: +List<S.RankedPlacement>) -> Data:
  match beam:
    case Nil{}: Unit
    case Con{head, tail}: Sigma<&2, &2, RankSafe(head), _ => RankedSafe(tail)>

def take_safe(+count: Nat, +beam: +List<S.RankedPlacement>, safe: RankedSafe(beam)) ->
  RankedSafe(List.take(&2, S.RankedPlacement, beam, count)):
  match count beam:
    case 0n Nil{}: Unit{}
    case 0n Con{head, tail}: Unit{}
    case 1n+more Nil{}: Unit{}
    case 1n+more Con{head, tail}:
      Tuple{one, rest} = safe
      Tuple{one, take_safe(more, tail, rest)}

def insert_branch(+first: Bool, +room: Nat, +candidate: S.RankedPlacement, +head: S.RankedPlacement,
  +tail: +List<S.RankedPlacement>, new_safe: RankSafe(candidate), old_safe: RankedSafe(Con{head, tail}),
  descend: Unit -> RankedSafe(S.insert_rank(room, candidate, tail))) ->
  RankedSafe(S.rank_branch(first,
    unit => Con{candidate, List.take(&2, S.RankedPlacement, Con{head, tail}, room)},
    unit => Con{head, S.insert_rank(room, candidate, tail)})):
  match first:
    case True{}: Tuple{new_safe, take_safe(room, Con{head, tail}, old_safe)}
    case False{}:
      Tuple{one, rest} = old_safe
      Tuple{one, descend(Unit{})}

def insert_safe(+width: Nat, +candidate: S.RankedPlacement, +beam: +List<S.RankedPlacement>,
  +new_safe: RankSafe(candidate), +old_safe: RankedSafe(beam)) ->
  RankedSafe(S.insert_rank(width, candidate, beam)):
  match width beam:
    case 0n _: Unit{}
    case 1n+room Nil{}: Tuple{new_safe, Unit{}}
    case 1n+ +room Con{+head, +tail}:
      Tuple{one, +rest} = old_safe
      insert_branch(S.before(candidate, head), room, candidate, head, tail, new_safe, Tuple{one, rest},
        unit => insert_safe(room, candidate, tail, new_safe, rest))

def rank_safe(+width: Nat, +choices: +List<S.Placement>, +beam: +List<S.RankedPlacement>,
  no_target: NoTarget(choices), safe: RankedSafe(beam)) ->
  RankedSafe(S.rank_placements(width, choices, beam)):
  match choices:
    case Nil{}: safe
    case Con{S.Placement{+move, G.State{+board, +bag}, +lines}, tail}:
      Tuple{one, rest} = no_target
      +rank = S.rank(S.Placement{move, G.State{board, bag}, lines})
      rank_safe(width, tail, S.insert_rank(width, rank, beam), rest, insert_safe(width, rank, beam, one, safe))

def unrank_safe(+beam: +List<S.RankedPlacement>, safe: RankedSafe(beam)) -> NoTarget(S.unrank(beam)):
  match beam:
    case Nil{}: Unit{}
    case Con{S.Rank{placement, cost}, tail}:
      Tuple{one, rest} = safe
      Tuple{one, unrank_safe(tail, rest)}

def select_safe(+width: Nat, +choices: +List<S.Placement>, safe: NoTarget(choices)) ->
  NoTarget(D.select(width, choices)):
  match width:
    case 0n: safe
    case 1n+room: unrank_safe(S.rank_placements(1n+room, choices, []),
      rank_safe(1n+room, choices, [], safe, Unit{}))

def dead_node(+fuel: Nat, +beam: Nat, +state: G.State, miss: {S.low_boundary(state) == False{} : Bool}) ->
  {S.solve(fuel, beam, S.Node{state, True{}, 0n}) == S.Missing{} : S.Answer}:
  match fuel:
    case 0n: {==}
    case 1n: {==}
    case 2n+more:
      %Equal.sym(Bool, S.low_boundary(state), False{}, miss) :
        {S.solve(1n+more, beam, S.Gate{state, _, 0n}) == S.Missing{} : S.Answer}
      {==}

def dead_moves(+fuel: Nat, +beam: Nat, +choices: +List<S.Placement>, safe: NoTarget(choices)) ->
  {S.solve(fuel, beam, S.Moves{choices, 1n}) == S.Missing{} : S.Answer}:
  match fuel choices:
    case 0n _: {==}
    case 1n+more Nil{}: {==}
    case 1n Con{S.Placement{move, state, lines}, tail}: {==}
    case 2n+ +more Con{S.Placement{+move, +state, lines}, +tail}:
      Tuple{miss, rest} = safe
      %Equal.sym(S.Answer, S.solve(1n+more, beam, S.Node{state, True{}, 0n}), S.Missing{},
        dead_node(1n+more, beam, state, miss)) :
        {S.solve(1n+more, beam, S.Fallback{tail, S.solve(1n+more, beam, S.Wrap{move, state, _}), 1n}) ==
          S.Missing{} : S.Answer}
      dead_moves(more, beam, tail, rest)

def skip_rank(fuel: Nat, +beam: Nat, +choices: +List<S.Placement>,
  missing: {D.has_target(choices) == False{} : Bool}) ->
  {S.solve(fuel, beam, S.Moves{D.select(beam, choices), 1n}) == S.Missing{} : S.Answer}:
  dead_moves(fuel, beam, D.select(beam, choices), select_safe(beam, choices, absent(choices, missing)))

def kept_safe(fresh: Bool, move: P.AtlasMove, +state: G.State, lines: Nat, +choices: +List<S.Placement>,
  no_hit: {S.low_boundary(state) == False{} : Bool}, safe: NoTarget(choices)) ->
  NoTarget(S.keep(move, state, lines, choices, fresh)):
  match fresh:
    case False{}: safe
    case True{}: Tuple{no_hit, safe}

def admitted_safe(fits: Bool, +move: P.AtlasMove, +state: G.State, +lines: Nat, +choices: +List<S.Placement>,
  no_hit: {S.low_boundary(state) == False{} : Bool}, safe: NoTarget(choices)) ->
  NoTarget(S.admit(move, state, lines, choices, fits)):
  match fits:
    case False{}: safe
    case True{}: kept_safe(Bool.not(S.seen(state, lines, choices)), move, state, lines, choices, no_hit, safe)

def no_return(+low: Bool, +turn: G.Turn, rotation: G.Rotation, column: Nat, +next: G.State, +lines: Nat,
  observed: {low == S.low_boundary(next) : Bool},
  rejected: {Deficit.impossible(State.turn_board(turn)) == True{} : Bool},
  played: {G.play(turn, rotation, column) == G.Played{next, lines} : G.Outcome}) ->
  {S.low_boundary(next) == False{} : Bool}:
  match low:
    case False{}: Equal.sym(Bool, False{}, S.low_boundary(next), observed)
    case True{}:
      +cut = Deficit.impossible(State.turn_board(turn))
      +miss = DeficitProof.sound(turn, rotation, column, next, lines, played,
        Equal.sym(Bool, True{}, S.low_boundary(next), observed))
      Empty.absurd({S.low_boundary(next) == False{} : Bool},
        A.false_true(Equal.trans(Bool, False{}, cut, True{}, Equal.sym(Bool, cut, False{}, miss), rejected)))

def outcome_safe(+turn: G.Turn, +move: P.AtlasMove, +outcome: G.Outcome, +prior: D.Scan,
  rejected: {Deficit.impossible(State.turn_board(turn)) == True{} : Bool},
  observed: {P.play_move(turn, move) == outcome : G.Outcome},
  safe: NoTarget(DiagProof.placements(prior))) ->
  NoTarget(DiagProof.placements(D.scan_one(move, outcome, prior))):
  match move outcome prior:
    case _ G.Invalid{} D.Scan{choices, generated, in_band}: safe
    case _ G.TopOut{} D.Scan{choices, generated, in_band}: safe
    case P.AtlasMove{+rotation, +column} G.Played{+state, +lines} D.Scan{+choices, +generated, +in_band}:
      +placement : P.AtlasMove = P.AtlasMove{rotation, column}
      +fits = S.within(state)
      %Equal.sym(+List<S.Placement>, DiagProof.placements(D.scan_played(placement, state, lines, choices, 1n+generated, in_band, fits)),
        S.admit(placement, state, lines, choices, fits),
        DiagProof.played(placement, state, lines, choices, 1n+generated, in_band, fits)) : NoTarget(_)
      admitted_safe(fits, placement, state, lines, choices,
        no_return(S.low_boundary(state), turn, rotation, column, state, lines, {==}, rejected, observed), safe)

def scan_safe(+moves: +List<P.AtlasMove>, +turn: G.Turn, +prior: D.Scan,
  +rejected: {Deficit.impossible(State.turn_board(turn)) == True{} : Bool},
  safe: NoTarget(DiagProof.placements(prior))) ->
  NoTarget(DiagProof.placements(D.scan(turn, moves, prior))):
  match moves:
    case Nil{}: safe
    case Con{+move, rest}:
      +outcome = P.play_move(turn, move)
      scan_safe(rest, turn, D.scan_one(move, outcome, prior), rejected,
        outcome_safe(turn, move, outcome, prior, rejected, {==}, safe))

def final_candidates_safe(+turn: G.Turn, +piece: G.Piece, rejected: {Deficit.impossible(State.turn_board(turn)) == True{} : Bool}) ->
  NoTarget(DiagProof.placements(D.scan_turn(piece, turn))):
  %DiagProof.direct_rotations(Pre.rotations(piece), piece, turn, D.Scan{[], 0n, 0n}) : NoTarget(DiagProof.placements(_))
  scan_safe(Pre.actions(piece), turn, D.Scan{[], 0n, 0n}, rejected, Unit{})

def skip_deficit(fuel: Nat, +beam: Nat, +turn: G.Turn, +piece: G.Piece,
  rejected: {Deficit.impossible(State.turn_board(turn)) == True{} : Bool}) ->
  {S.solve(fuel, beam, S.Moves{S.search_placements(beam, turn, piece), 1n}) == S.Missing{} : S.Answer}:
  %DiagProof.direct_selection(beam, turn, piece) :
    {S.solve(fuel, beam, S.Moves{_, 1n}) == S.Missing{} : S.Answer}
  +choices = DiagProof.placements(D.scan_turn(piece, turn))
  dead_moves(fuel, beam, D.select(beam, choices), select_safe(beam, choices, final_candidates_safe(turn, piece, rejected)))

def pending_answer(beam: Nat, machine: D.Machine) -> S.Answer:
  match machine:
    case D.Eval{fuel, work, at, retried, stack}: S.solve(fuel, beam, work)
    case D.Reply{answer, stack}: answer
    case D.Finished{answer}: answer

def prepared_answer(beam: Nat, prepared: D.Machine & D.Observation) -> S.Answer:
  (machine, event) = prepared
  pending_answer(beam, machine)

def rank_prepared(+has_hit: Bool, +fuel: Nat, +beam: Nat, +turn: G.Turn, piece: G.Piece, stack: +List<D.Frame>,
  +counts: D.Scan, observed: {has_hit == D.has_target(DiagProof.placements(counts)) : Bool}) ->
  {prepared_answer(beam, D.final_choices(has_hit, fuel, beam, turn, piece, stack, counts)) ==
    S.solve(fuel, beam, S.Moves{D.select(beam, DiagProof.placements(counts)), 1n}) : S.Answer}:
  match has_hit turn counts:
    case False{} _ D.Scan{+choices, generated, in_band}:
      +reference = S.solve(fuel, beam, S.Moves{D.select(beam, choices), 1n})
      Equal.sym(S.Answer, reference, S.Missing{},
        skip_rank(fuel, beam, choices, Equal.sym(Bool, False{}, D.has_target(choices), observed)))
    case True{} G.Turn{board, bag, actual} D.Scan{choices, generated, in_band}: {==}

def scan_prepared(+fuel: Nat, +beam: Nat, turn: G.Turn, piece: G.Piece, stack: +List<D.Frame>, +counts: D.Scan) ->
  {prepared_answer(beam, D.final_scan(fuel, beam, turn, piece, stack, counts)) ==
    S.solve(fuel, beam, S.Moves{D.select(beam, DiagProof.placements(counts)), 1n}) : S.Answer}:
  match counts:
    case D.Scan{+choices, generated, in_band}:
      rank_prepared(D.has_target(choices), fuel, beam, turn, piece, stack, D.Scan{choices, generated, in_band}, {==})

def validate_miss(+low: Bool, +state: G.State, fits: {S.within(state) == True{} : Bool},
  miss: {D.validate_target(low, state) == False{} : Bool}) -> {low == False{} : Bool}:
  match low:
    case False{}: {==}
    case True{}: Equal.trans(Bool, True{}, S.within(state), False{},
      Equal.sym(Bool, S.within(state), True{}, fits), miss)

def probe_admit(+fits: Bool, +move: P.AtlasMove, +state: G.State, +lines: Nat,
  +choices: +List<S.Placement>, observed: {fits == S.within(state) : Bool},
  miss: {D.outcome_hits(G.Played{state, lines}) == False{} : Bool}, safe: NoTarget(choices)) ->
  NoTarget(S.admit(move, state, lines, choices, fits)):
  match fits:
    case False{}: safe
    case True{}: admitted_safe(True{}, move, state, lines, choices,
      validate_miss(S.low_boundary(state), state, Equal.sym(Bool, True{}, S.within(state), observed), miss), safe)

def probe_outcome(+move: P.AtlasMove, +outcome: G.Outcome, +prior: D.Scan,
  miss: {D.outcome_hits(outcome) == False{} : Bool}, safe: NoTarget(DiagProof.placements(prior))) ->
  NoTarget(DiagProof.placements(D.scan_one(move, outcome, prior))):
  match outcome prior:
    case G.Invalid{} D.Scan{choices, generated, in_band}: safe
    case G.TopOut{} D.Scan{choices, generated, in_band}: safe
    case G.Played{+state, +lines} D.Scan{+choices, +generated, +in_band}:
      +fits = S.within(state)
      %Equal.sym(+List<S.Placement>, DiagProof.placements(D.scan_played(move, state, lines, choices, 1n+generated, in_band, fits)),
        S.admit(move, state, lines, choices, fits), DiagProof.played(move, state, lines, choices, 1n+generated, in_band, fits)) :
        NoTarget(_)
      probe_admit(fits, move, state, lines, choices, {==}, miss, safe)

def columns_before(+count: Nat, column: Nat, rotation: G.Rotation, turn: G.Turn, +found: Bool,
  miss: {D.target_columns(count, column, rotation, turn, found) == False{} : Bool}) ->
  {found == False{} : Bool}:
  match count found:
    case _ False{}: {==}
    case 0n True{}: miss
    case 1n+more True{}: miss

def probe_columns(+count: Nat, +column: Nat, +rotation: G.Rotation, +turn: G.Turn,
  +found: Bool, +prior: D.Scan,
  +miss: {D.target_columns(count, column, rotation, turn, found) == False{} : Bool},
  safe: NoTarget(DiagProof.placements(prior))) ->
  NoTarget(DiagProof.placements(D.scan_columns(count, column, rotation, turn, prior))):
  match count found:
    case _ True{}: Empty.absurd(NoTarget(DiagProof.placements(D.scan_columns(count, column, rotation, turn, prior))),
      A.false_true(Equal.sym(Bool, True{}, False{}, columns_before(count, column, rotation, turn, True{}, miss))))
    case 0n False{}: safe
    case 1n+ +more False{}:
      +move : P.AtlasMove = P.AtlasMove{rotation, column}
      +outcome = P.play_move(turn, move)
      +hit = D.outcome_hits(outcome)
      probe_columns(more, 1n+column, rotation, turn, hit, D.scan_one(move, outcome, prior), miss,
        probe_outcome(move, outcome, prior, columns_before(more, 1n+column, rotation, turn, hit, miss), safe))

def rotations_before(+rotations: +List<G.Rotation>, piece: G.Piece, turn: G.Turn, +found: Bool,
  miss: {D.target_rotations(rotations, piece, turn, found) == False{} : Bool}) -> {found == False{} : Bool}:
  match rotations found:
    case _ False{}: {==}
    case Nil{} True{}: miss
    case Con{rotation, tail} True{}: miss

def probe_rotations(+rotations: +List<G.Rotation>, +piece: G.Piece, +turn: G.Turn, +found: Bool, +prior: D.Scan,
  +miss: {D.target_rotations(rotations, piece, turn, found) == False{} : Bool},
  safe: NoTarget(DiagProof.placements(prior))) ->
  NoTarget(DiagProof.placements(D.scan_rotations(rotations, piece, turn, prior))):
  match rotations found:
    case _ True{}: Empty.absurd(NoTarget(DiagProof.placements(D.scan_rotations(rotations, piece, turn, prior))),
      A.false_true(Equal.sym(Bool, True{}, False{}, rotations_before(rotations, piece, turn, True{}, miss))))
    case Nil{} False{}: safe
    case Con{+rotation, +tail} False{}:
      +count = Pre.starts(G.shape(piece, rotation))
      +hit = D.target_columns(count, 0n, rotation, turn, False{})
      probe_rotations(tail, piece, turn, hit, D.scan_columns(count, 0n, rotation, turn, prior), miss,
        probe_columns(count, 0n, rotation, turn, False{}, prior, rotations_before(tail, piece, turn, hit, miss), safe))

def probe_missing(+turn: G.Turn, +piece: G.Piece, miss: {D.plays_to_target(piece, turn) == False{} : Bool}) ->
  NoTarget(DiagProof.placements(D.scan_turn(piece, turn))):
  probe_rotations(Pre.rotations(piece), piece, turn, False{}, D.Scan{[], 0n, 0n}, miss, Unit{})

def probe_prepared(+hit: Bool, +fuel: Nat, +beam: Nat, +turn: G.Turn, +piece: G.Piece, +stack: +List<D.Frame>,
  observed: {hit == D.plays_to_target(piece, turn) : Bool}) ->
  {prepared_answer(beam, D.terminal_probe(hit, fuel, beam, turn, piece, stack)) ==
    S.solve(fuel, beam, S.Moves{S.search_placements(beam, turn, piece), 1n}) : S.Answer}:
  match hit turn:
    case True{} _:
      %DiagProof.direct_selection(beam, turn, piece) :
        {prepared_answer(beam, D.final_scan(fuel, beam, turn, piece, stack, D.scan_turn(piece, turn))) ==
          S.solve(fuel, beam, S.Moves{_, 1n}) : S.Answer}
      scan_prepared(fuel, beam, turn, piece, stack, D.scan_turn(piece, turn))
    case False{} G.Turn{+board, +bag, +actual}:
      +seen : G.Turn = G.Turn{board, bag, actual}
      +all = DiagProof.placements(D.scan_turn(piece, seen))
      %DiagProof.direct_selection(beam, seen, piece) :
        {S.Missing{} == S.solve(fuel, beam, S.Moves{_, 1n}) : S.Answer}
      Equal.sym(S.Answer, S.solve(fuel, beam, S.Moves{D.select(beam, all), 1n}), S.Missing{},
        dead_moves(fuel, beam, D.select(beam, all), select_safe(beam, all,
          probe_missing(seen, piece, Equal.sym(Bool, False{}, D.plays_to_target(piece, seen), observed)))))

def final_prepared(+reject: Bool, +fuel: Nat, +beam: Nat, +turn: G.Turn, +piece: G.Piece, +stack: +List<D.Frame>,
  observed: {reject == Deficit.impossible(State.turn_board(turn)) : Bool}) ->
  {prepared_answer(beam, D.final_generate(reject, fuel, beam, turn, piece, stack)) ==
    S.solve(fuel, beam, S.Moves{S.search_placements(beam, turn, piece), 1n}) : S.Answer}:
  match reject turn:
    case True{} G.Turn{+board, +bag, +actual}:
      +seen : G.Turn = G.Turn{board, bag, actual}
      +reference = S.solve(fuel, beam, S.Moves{S.search_placements(beam, seen, piece), 1n})
      Equal.sym(S.Answer, reference, S.Missing{},
        skip_deficit(fuel, beam, seen, piece, Equal.sym(Bool, True{}, Deficit.impossible(board), observed)))
    case False{} _: probe_prepared(D.plays_to_target(piece, turn), fuel, beam, turn, piece, stack, {==})

def prepare(+fuel: Nat, +beam: Nat, +turn: G.Turn, +piece: G.Piece, at: D.Position, stack: +List<D.Frame>) ->
  {prepared_answer(beam, D.generate(3n+fuel, beam, turn, piece, 1n, at, stack)) ==
    S.solve(3n+fuel, beam, S.Moves{S.search_placements(beam, turn, piece), 1n}) : S.Answer}:
  final_prepared(Deficit.impossible(State.turn_board(turn)), 3n+fuel, beam, turn, piece, stack, {==})
