import Base
import ../Tetris/Game.bend as G
import ../Tetris/Return.bend as Return
import ../Tetris/Policy.bend as P
import ../Tetris/ReturnSearch.bend as S
import ../Tetris/ReturnDiagnostics.bend as D
import ../Tetris/Predecessor.bend as Pre
import ./ReturnSearch.bend as Search

def placements(scan: D.Scan) -> +List<S.Placement>:
  D.Scan{choices, generated, in_band} = scan
  choices

def played(+move: P.AtlasMove, +state: G.State, +lines: Nat, +choices: +List<S.Placement>,
  +generated: Nat, +in_band: Nat, +fits: Bool) ->
  {placements(D.scan_played(move, state, lines, choices, generated, in_band, fits)) ==
    S.admit(move, state, lines, choices, fits) : +List<S.Placement>}:
  match fits:
    case False{}: {==}
    case True{}: {==}

def one(+move: P.AtlasMove, +outcome: G.Outcome, +prior: D.Scan) ->
  {placements(D.scan_one(move, outcome, prior)) ==
    S.add_outcome(move, outcome, placements(prior)) : +List<S.Placement>}:
  match outcome prior:
    case G.Invalid{} D.Scan{choices, generated, in_band}: {==}
    case G.TopOut{} D.Scan{choices, generated, in_band}: {==}
    case G.Played{+state, lines} D.Scan{choices, generated, in_band}:
      played(move, state, lines, choices, 1n+generated, in_band, S.within(state))

def fold(+turn: G.Turn, +moves: +List<P.AtlasMove>, +prior: D.Scan) ->
  {placements(D.scan(turn, moves, prior)) ==
    S.scan(moves, turn, placements(prior)) : +List<S.Placement>}:
  match moves:
    case Nil{}: {==}
    case Con{+head, +tail}:
      +outcome = P.play_move(turn, head)
      +next = D.scan_one(head, outcome, prior)
      Equal.trans(+List<S.Placement>, placements(D.scan(turn, tail, next)),
        S.scan(tail, turn, placements(next)), S.scan(tail, turn, S.add_outcome(head, outcome, placements(prior))),
        fold(turn, tail, next), Equal.cong(+List<S.Placement>, +List<S.Placement>,
          choices => S.scan(tail, turn, choices), placements(next),
          S.add_outcome(head, outcome, placements(prior)), one(head, outcome, prior)))

def selection(+beam: Nat, +turn: G.Turn, +piece: G.Piece) ->
  {D.select(beam, placements(D.scan(turn, Pre.actions(piece), D.Scan{[], 0n, 0n}))) ==
    S.search_placements(beam, turn, piece) : +List<S.Placement>}:
  match beam:
    case 0n: Equal.trans(+List<S.Placement>,
      placements(D.scan(turn, Pre.actions(piece), D.Scan{[], 0n, 0n})),
      S.scan(Pre.actions(piece), turn, []), S.unique_placements(turn, piece),
      fold(turn, Pre.actions(piece), D.Scan{[], 0n, 0n}),
      Equal.sym(+List<S.Placement>, S.unique_placements(turn, piece), S.scan(Pre.actions(piece), turn, []),
        Search.direct_scan(piece, turn)))
    case 1n+ +room:
      %Equal.sym(+List<S.Placement>, S.unique_placements(turn, piece), S.scan(Pre.actions(piece), turn, []),
        Search.direct_scan(piece, turn)) :
        {D.select(1n+room, placements(D.scan(turn, Pre.actions(piece), D.Scan{[], 0n, 0n}))) ==
          D.select(1n+room, _) : +List<S.Placement>}
      Equal.cong(+List<S.Placement>, +List<S.Placement>, choices => D.select(1n+room, choices),
        placements(D.scan(turn, Pre.actions(piece), D.Scan{[], 0n, 0n})),
        S.scan(Pre.actions(piece), turn, []), fold(turn, Pre.actions(piece), D.Scan{[], 0n, 0n}))

def direct_columns(+count: Nat, +column: Nat, +rotation: G.Rotation,
  +tail: +List<P.AtlasMove>, +turn: G.Turn, +prior: D.Scan) ->
  {D.scan(turn, Pre.columns(count, column, rotation, tail), prior) ==
    D.scan(turn, tail, D.scan_columns(count, column, rotation, turn, prior)) : D.Scan}:
  match count:
    case 0n: {==}
    case 1n+more:
      +move : P.AtlasMove = P.AtlasMove{rotation, column}
      direct_columns(more, 1n+column, rotation, tail, turn,
        D.scan_one(move, P.play_move(turn, move), prior))

def direct_rotations(+rotations: +List<G.Rotation>, +piece: G.Piece, +turn: G.Turn, +prior: D.Scan) ->
  {D.scan(turn, Pre.rotation_actions(rotations, piece), prior) ==
    D.scan_rotations(rotations, piece, turn, prior) : D.Scan}:
  match rotations:
    case Nil{}: {==}
    case Con{+rotation, +rest}:
      +count = Pre.starts(G.shape(piece, rotation))
      +after = D.scan_columns(count, 0n, rotation, turn, prior)
      Equal.trans(D.Scan,
        D.scan(turn, Pre.columns(count, 0n, rotation, Pre.rotation_actions(rest, piece)), prior),
        D.scan(turn, Pre.rotation_actions(rest, piece), after),
        D.scan_rotations(rest, piece, turn, after),
        direct_columns(count, 0n, rotation, Pre.rotation_actions(rest, piece), turn, prior),
        direct_rotations(rest, piece, turn, after))

def direct_selection(+beam: Nat, +turn: G.Turn, +piece: G.Piece) ->
  {D.select(beam, placements(D.scan_turn(piece, turn))) == S.search_placements(beam, turn, piece) : +List<S.Placement>}:
  %direct_rotations(Pre.rotations(piece), piece, turn, D.Scan{[], 0n, 0n}) :
    {D.select(beam, placements(_)) == S.search_placements(beam, turn, piece) : +List<S.Placement>}
  selection(beam, turn, piece)

def original_draw(+fuel: Nat, +state: G.State, +left: Nat, +piece: G.Piece, todo: +List<G.Piece>,
  edges: +List<Return.ReturnEdge>, stack: +List<D.Frame>) -> D.Machine:
  D.Eval{fuel, S.Drawn{piece, G.draw(state, piece), left}, D.state_pos(state, left), False{},
    Con{D.Draws{fuel, state, left, todo, edges}, stack}}

def second_step(beam: Nat, report: D.Machine & D.Observation) -> D.Machine & D.Observation:
  (machine, _event) = report
  D.step(beam, machine)

def skips_absent(+fuel: Nat, +beam: Nat, +state: G.State, +left: Nat, +piece: G.Piece, +todo: +List<G.Piece>,
  +edges: +List<Return.ReturnEdge>, +stack: +List<D.Frame>,
  absent: {None{} == G.draw(state, piece) : Maybe<&2, G.Turn>}) ->
  {second_step(beam, D.step(beam, original_draw(1n+fuel, state, left, piece, todo, edges, stack))) ==
    (D.next_draw(1n+fuel, state, left, Con{piece, todo}, edges, stack), D.Quiet{}) : D.Machine & D.Observation}:
  %absent :
    {second_step(beam, D.step(beam, D.Eval{1n+fuel, S.Drawn{piece, _, left}, D.state_pos(state, left), False{},
      Con{D.Draws{1n+fuel, state, left, todo, edges}, stack}})) ==
      (D.draw_work(1n+fuel, state, left, piece, _, todo, edges, stack,
        unit => D.next_draw(1n+fuel, state, left, todo, Con{S.dummy(), edges}, stack)), D.Quiet{}) :
      D.Machine & D.Observation}
  {==}

def keeps_drawn(+fuel: Nat, +state: G.State, +left: Nat, +piece: G.Piece, +todo: +List<G.Piece>,
  +edges: +List<Return.ReturnEdge>, +stack: +List<D.Frame>, +turn: G.Turn,
  present: {Some{turn} == G.draw(state, piece) : Maybe<&2, G.Turn>}) ->
  {original_draw(1n+fuel, state, left, piece, todo, edges, stack) ==
    D.next_draw(1n+fuel, state, left, Con{piece, todo}, edges, stack) : D.Machine}:
  %present :
    {D.Eval{1n+fuel, S.Drawn{piece, _, left}, D.state_pos(state, left), False{},
      Con{D.Draws{1n+fuel, state, left, todo, edges}, stack}} ==
      D.draw_work(1n+fuel, state, left, piece, _, todo, edges, stack,
        unit => D.next_draw(1n+fuel, state, left, todo, Con{S.dummy(), edges}, stack)) : D.Machine}
  {==}

def keeps_zero_draw(+state: G.State, +left: Nat, +piece: G.Piece, +todo: +List<G.Piece>,
  +edges: +List<Return.ReturnEdge>, +stack: +List<D.Frame>) ->
  {original_draw(0n, state, left, piece, todo, edges, stack) ==
    D.next_draw(0n, state, left, Con{piece, todo}, edges, stack) : D.Machine}:
  {==}

def direct_selection_at(+left: Nat, +beam: Nat, +turn: G.Turn, +piece: G.Piece) ->
  {S.select_at(left, beam, placements(D.scan_turn(piece, turn))) == S.search_placements_at(left, beam, turn, piece)
    : +List<S.Placement>}:
  %direct_rotations(Pre.rotations(piece), piece, turn, D.Scan{[], 0n, 0n}) :
    {S.select_at(left, beam, placements(_)) == S.search_placements_at(left, beam, turn, piece) : +List<S.Placement>}
  %Equal.sym(+List<S.Placement>, placements(D.scan(turn, Pre.actions(piece), D.Scan{[], 0n, 0n})),
    S.scan(Pre.actions(piece), turn, []), fold(turn, Pre.actions(piece), D.Scan{[], 0n, 0n})) :
    {S.select_at(left, beam, _) == S.search_placements_at(left, beam, turn, piece) : +List<S.Placement>}
  %Search.direct_scan(piece, turn) :
    {S.select_at(left, beam, _) == S.search_placements_at(left, beam, turn, piece) : +List<S.Placement>}
  {==}
