import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Return.bend as R
import ../Tetris/ReturnDag.bend as D
import ../Tetris/ReturnSearch.bend as S
import ./Equality.bend as E
import ./Return.bend as ReturnProof
import ./Policy.bend as PolicyProof
import ./Arithmetic.bend as Arithmetic
import ../Tetris/Equality.bend as Exact
import ../Tetris/Predecessor.bend as Pre
import ../Tetris/Occupancy.bend as O
import ./BoardHeight.bend as Height
import ./ReturnDag.bend as DagProof
import ../Tetris/ReturnBank.bend as Bank
import ./ReturnBank.bend as BankProof

def horizon(+fuel: Nat, +beam: Nat, +state: G.State, +ready: Bool) ->
  {S.solve(1n+fuel, beam, S.Gate{state, ready, 0n}) ==
    Bool.pick(S.Answer, ready, S.Tree{R.Finish{}}, S.Missing{}) : S.Answer}:
  match ready:
    case True{}: {==}
    case False{}: {==}

# The scan without an action list has the same ordered results as the reference.
def columns_scan(+count: Nat, +column: Nat, +rotation: G.Rotation,
  +tail: +List<P.AtlasMove>, +turn: G.Turn, +placed: +List<S.Placement>) ->
  {S.scan(Pre.columns(count, column, rotation, tail), turn, placed) ==
    S.scan(tail, turn, S.scan_columns(count, column, rotation, turn, placed)) : +List<S.Placement>}:
  match count:
    case 0n: {==}
    case 1n+more:
      +move : P.AtlasMove = P.AtlasMove{rotation, column}
      columns_scan(more, 1n+column, rotation, tail, turn,
        S.add_outcome(move, P.play_move(turn, move), placed))

def rotations_scan(+rotations: +List<G.Rotation>, +piece: G.Piece, +turn: G.Turn,
  +placed: +List<S.Placement>) ->
  {S.scan(Pre.rotation_actions(rotations, piece), turn, placed) ==
    S.scan_rotations(rotations, piece, turn, placed) : +List<S.Placement>}:
  match rotations:
    case Nil{}: {==}
    case Con{+rotation, +rest}:
      +count = Pre.starts(G.shape(piece, rotation))
      +after = S.scan_columns(count, 0n, rotation, turn, placed)
      Equal.trans(+List<S.Placement>,
        S.scan(Pre.columns(count, 0n, rotation, Pre.rotation_actions(rest, piece)), turn, placed),
        S.scan(Pre.rotation_actions(rest, piece), turn, after),
        S.scan_rotations(rest, piece, turn, after),
        columns_scan(count, 0n, rotation, Pre.rotation_actions(rest, piece), turn, placed),
        rotations_scan(rest, piece, turn, after))

def direct_scan(+piece: G.Piece, +turn: G.Turn) ->
  {S.unique_placements(turn, piece) == S.scan(Pre.actions(piece), turn, []) : +List<S.Placement>}:
  Equal.sym(+List<S.Placement>, S.scan(Pre.actions(piece), turn, []),
    S.unique_placements(turn, piece), rotations_scan(Pre.rotations(piece), piece, turn, []))

# Deduplication may merge only the same complete state and the same clear count.
def duplicate_sound(+state: G.State, +other: G.State, +move: P.AtlasMove,
  +lines: Nat, +count: Nat,
  +checked: {S.same_result(state, lines, S.Placement{move, other, count}) == True{} : Bool}) ->
  {state == other : G.State} & {lines == count : Nat}:
  (E.state_sound(state, other,
     E.and_left(Exact.state_same(state, other), Nat.is_eq(lines, count), checked)),
   DagProof.nat_sound(lines, count,
     E.and_right(Exact.state_same(state, other), Nat.is_eq(lines, count), checked)))

def rest(+tree: R.ReturnTree, +state: G.State,
  accepted: {S.accept(tree, state) == True{} : Bool}) ->
  {Bool.and(S.edges_within(tree), Bool.and(D.nonempty(tree),
    Bool.and(D.bounded(tree, S.placement_cap()), R.check(tree, R.Boundary{1n}, state)))) == True{} : Bool}:
  E.and_right(S.within(state), Bool.and(S.edges_within(tree), Bool.and(D.nonempty(tree),
    Bool.and(D.bounded(tree, S.placement_cap()), R.check(tree, R.Boundary{1n}, state)))), accepted)

def root_height(+tree: R.ReturnTree, +state: G.State,
  accepted: {S.accept(tree, state) == True{} : Bool}) -> {S.within(state) == True{} : Bool}:
  E.and_left(S.within(state), Bool.and(S.edges_within(tree), Bool.and(D.nonempty(tree),
    Bool.and(D.bounded(tree, S.placement_cap()), R.check(tree, R.Boundary{1n}, state)))), accepted)

def edge_height(+tree: R.ReturnTree, +state: G.State,
  accepted: {S.accept(tree, state) == True{} : Bool}) -> {S.edges_within(tree) == True{} : Bool}:
  E.and_left(S.edges_within(tree), Bool.and(D.nonempty(tree),
    Bool.and(D.bounded(tree, S.placement_cap()), R.check(tree, R.Boundary{1n}, state))),
    rest(tree, state, accepted))

def progress(+tree: R.ReturnTree, +state: G.State,
  accepted: {S.accept(tree, state) == True{} : Bool}) -> {D.nonempty(tree) == True{} : Bool}:
  E.and_left(D.nonempty(tree), Bool.and(D.bounded(tree, S.placement_cap()),
    R.check(tree, R.Boundary{1n}, state)),
    E.and_right(S.edges_within(tree), Bool.and(D.nonempty(tree),
      Bool.and(D.bounded(tree, S.placement_cap()), R.check(tree, R.Boundary{1n}, state))),
      rest(tree, state, accepted)))

def limit(+tree: R.ReturnTree, +state: G.State,
  accepted: {S.accept(tree, state) == True{} : Bool}) ->
  {D.bounded(tree, S.placement_cap()) == True{} : Bool}:
  E.and_left(D.bounded(tree, S.placement_cap()), R.check(tree, R.Boundary{1n}, state),
    E.and_right(D.nonempty(tree), Bool.and(D.bounded(tree, S.placement_cap()),
      R.check(tree, R.Boundary{1n}, state)),
      E.and_right(S.edges_within(tree), Bool.and(D.nonempty(tree),
        Bool.and(D.bounded(tree, S.placement_cap()), R.check(tree, R.Boundary{1n}, state))),
        rest(tree, state, accepted))))

def replay(+tree: R.ReturnTree, +state: G.State,
  accepted: {S.accept(tree, state) == True{} : Bool}) ->
  R.Meaning(tree, R.Boundary{1n}, state):
  ReturnProof.sound(tree, R.Boundary{1n}, state,
    E.and_right(D.bounded(tree, S.placement_cap()), R.check(tree, R.Boundary{1n}, state),
      E.and_right(D.nonempty(tree), Bool.and(D.bounded(tree, S.placement_cap()),
        R.check(tree, R.Boundary{1n}, state)),
        E.and_right(S.edges_within(tree), Bool.and(D.nonempty(tree),
          Bool.and(D.bounded(tree, S.placement_cap()), R.check(tree, R.Boundary{1n}, state))),
          rest(tree, state, accepted)))))

def checked_entry(+roots: +List<S.RootWitness>,
  checked: {S.verified(S.Candidate{roots}) == True{} : Bool}) -> {S.entry(roots) == True{} : Bool}:
  E.and_left(S.entry(roots), Bool.and(S.check_roots(roots, S.root_target(roots)),
    S.consistent(S.all_choices(roots, []))), checked)

def checked_roots(+roots: +List<S.RootWitness>,
  checked: {S.verified(S.Candidate{roots}) == True{} : Bool}) ->
  {S.check_roots(roots, S.root_target(roots)) == True{} : Bool}:
  E.and_left(S.check_roots(roots, S.root_target(roots)), S.consistent(S.all_choices(roots, [])),
    E.and_right(S.entry(roots), Bool.and(S.check_roots(roots, S.root_target(roots)),
      S.consistent(S.all_choices(roots, []))), checked))

def join_root_checks(+low: Bool, +row: Bool, +rest_low: Bool, +rest_bank: Bool,
  low_ok: {low == True{} : Bool}, row_ok: {row == True{} : Bool},
  tail: {rest_low == True{} : Bool} & {rest_bank == True{} : Bool}) ->
  {Bool.and(low, rest_low) == True{} : Bool} & {Bool.and(row, rest_bank) == True{} : Bool}:
  (left, right) = tail
  (PolicyProof.and_intro(low, rest_low, low_ok, left),
    PolicyProof.and_intro(row, rest_bank, row_ok, right))

def root_checks(+roots: +List<S.RootWitness>, +goal: R.ReturnTarget,
  +checked: {S.check_roots(roots, goal) == True{} : Bool}) ->
  {S.low_roots(roots) == True{} : Bool} & {Bank.check(S.root_rows(roots), goal) == True{} : Bool}:
  match roots:
    case Nil{}: ({==}, {==})
    case Con{S.RootWitness{+board, +tree}, +rest}:
      +state : G.State = G.State{board, 0}
      +low = S.low_boundary(state)
      +envelope = S.inside_envelope(tree, state)
      +row = Bank.check_row(tree, goal, state)
      +remaining = S.check_roots(rest, goal)
      +low_ok = E.and_left(low, Bool.and(envelope, Bool.and(row, remaining)), checked)
      +suffix = E.and_right(low, Bool.and(envelope, Bool.and(row, remaining)), checked)
      +replay = E.and_right(envelope, Bool.and(row, remaining), suffix)
      +row_ok = E.and_left(row, remaining, replay)
      join_root_checks(low, row, S.low_roots(rest), Bank.check(S.root_rows(rest), goal),
        low_ok, row_ok, root_checks(rest, goal, E.and_right(row, remaining, replay)))

def roots_are_low(+roots: +List<S.RootWitness>, +goal: R.ReturnTarget,
  checked: {S.check_roots(roots, goal) == True{} : Bool}) -> {S.low_roots(roots) == True{} : Bool}:
  Pair.fst({S.low_roots(roots) == True{} : Bool}, {Bank.check(S.root_rows(roots), goal) == True{} : Bool},
    root_checks(roots, goal, checked))


def choose_board(+board: G.Board, +head: G.Board, +tail: +List<G.Board>, same: Bool,
  aligned: {Exact.board_same(board, head) == same : Bool},
  checked: {Bool.or(same, S.contains(board, tail)) == True{} : Bool},
  recurse: {S.contains(board, tail) == True{} : Bool} -> Exact.Member(G.Board, board, tail)) ->
  Exact.Member(G.Board, board, Con{head, tail}):
  match same:
    case True{}: Inl{E.board_sound(board, head, aligned)}
    case False{}: Inr{recurse(checked)}

# The Boolean closure lookup denotes exact board membership, not a hash match.
def contains_sound(+board: G.Board, +boards: +List<G.Board>,
  checked: {S.contains(board, boards) == True{} : Bool}) ->
  Exact.Member(G.Board, board, boards):
  match boards:
    case Nil{}: Arithmetic.false_true(checked)
    case Con{+head, +tail}:
      choose_board(board, head, tail, Exact.board_same(board, head), {==}, checked,
        later => contains_sound(board, tail, later))

def checked_choices(+roots: +List<S.RootWitness>,
  checked: {S.verified(S.Candidate{roots}) == True{} : Bool}) ->
  {S.consistent(S.all_choices(roots, [])) == True{} : Bool}:
  E.and_right(S.check_roots(roots, S.root_target(roots)), S.consistent(S.all_choices(roots, [])),
    E.and_right(S.entry(roots), Bool.and(S.check_roots(roots, S.root_target(roots)),
      S.consistent(S.all_choices(roots, []))), checked))

def new_game(+pieces: +List<G.Piece>, +roots: +List<S.RootWitness>,
  +verified: {S.verified(S.Candidate{roots}) == True{} : Bool}) ->
  {Bank.run(pieces, S.root_rows(roots), S.entry_tree(roots))(G.init()) == True{} : Bool}:
  +goal = S.root_target(roots)
  +tree = S.entry_tree(roots)
  closed = Pair.snd({S.low_roots(roots) == True{} : Bool}, {Bank.closed(S.root_rows(roots)) == True{} : Bool},
    root_checks(roots, goal, checked_roots(roots, verified)))
  +replay = E.and_right(S.inside_envelope(tree, G.init()), Bank.check_row(tree, goal, G.init()),
    checked_entry(roots, verified))
  BankProof.run_closed(pieces, S.root_rows(roots), tree, G.init(), closed,
    E.and_right(D.nonempty(tree), R.check(tree, goal, G.init()), replay))

def height_filter(+state: G.State) ->
  {S.within(state) == Bool.and(P.node_valid(state), Nat.is_le(R.board_height(R.state_board(state)), 6n)) : Bool}:
  match state:
    case G.State{+board, +bag}:
      Equal.cong(Nat, Bool, height => Bool.and(P.node_valid(G.State{board, bag}), Nat.is_le(height, 6n)),
        G.height(O.rows(board)), R.board_height(board), Height.exact(board))

def low_filter(+board: G.Board, +exhausted: Bool) ->
  {S.low_if_empty(board, exhausted) == Bool.and(exhausted, Nat.is_le(R.board_height(board), 1n)) : Bool}:
  match exhausted:
    case False{}: {==}
    case True{}: Equal.cong(Nat, Bool, height => Nat.is_le(height, 1n),
      G.height(O.rows(board)), R.board_height(board), Height.exact(board))

def boundary_filter(+state: G.State) -> {S.low_boundary(state) == R.boundary(1n, state) : Bool}:
  match state:
    case G.State{board, bag}: low_filter(board, U32.is_zero(bag))

def one_move_budget(+beam: Nat, +choices: +List<S.Placement>, +left: Nat) ->
  {S.solve(1n, beam, S.Moves{choices, left}) == S.Missing{} : S.Answer}:
  match choices left:
    case Nil{} 0n: {==}
    case Nil{} 1n+rest: {==}
    case Con{head, tail} 0n: {==}
    case Con{S.Placement{move, state, lines}, tail} 1n+more: {==}

def two_move_budget(+beam: Nat, +choices: +List<S.Placement>, +left: Nat) ->
  {S.solve(2n, beam, S.Moves{choices, left}) == S.Missing{} : S.Answer}:
  match choices left:
    case Nil{} 0n: {==}
    case Nil{} 1n+rest: {==}
    case Con{head, tail} 0n: {==}
    case Con{S.Placement{move, state, lines}, tail} 1n+more: {==}

def skip_dead_draw(+fuel: Nat, +beam: Nat, +turn: G.Turn, +piece: G.Piece, +left: Nat) ->
  {S.solve(fuel, beam, S.Moves{S.draw_choices(fuel, beam, turn, piece, left), left}) ==
    S.solve(fuel, beam, S.Moves{S.search_placements_at(left, beam, turn, piece), left}) : S.Answer}:
  match fuel:
    case 0n: {==}
    case 1n: Equal.trans(S.Answer, S.solve(1n, beam, S.Moves{[], left}),
      S.Missing{}, S.solve(1n, beam, S.Moves{S.search_placements_at(left, beam, turn, piece), left}),
      one_move_budget(beam, [], left),
      Equal.sym(S.Answer, S.solve(1n, beam, S.Moves{S.search_placements_at(left, beam, turn, piece), left}),
        S.Missing{}, one_move_budget(beam, S.search_placements_at(left, beam, turn, piece), left)))
    case 2n: Equal.trans(S.Answer, S.solve(2n, beam, S.Moves{[], left}),
      S.Missing{}, S.solve(2n, beam, S.Moves{S.search_placements_at(left, beam, turn, piece), left}),
      two_move_budget(beam, [], left),
      Equal.sym(S.Answer, S.solve(2n, beam, S.Moves{S.search_placements_at(left, beam, turn, piece), left}),
        S.Missing{}, two_move_budget(beam, S.search_placements_at(left, beam, turn, piece), left)))
    case 3n+more: {==}
