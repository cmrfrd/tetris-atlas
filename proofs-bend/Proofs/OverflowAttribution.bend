import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as State
import ../Tetris/Cells.bend as C
import ../Tetris/Placement.bend as P
import ../Tetris/Occupancy.bend as GameOccupancy
import ./Arithmetic.bend as A
import ./Limits.bend as Limits
import ./Merge.bend as Merge
import ./Occupancy.bend as Occupancy
import ./Support.bend as Support
import ./ClearProvenance.bend as ClearProvenance
import ./PotentialCount.bend as PotentialCount
import ./InverseGrid.bend as InverseGrid
import ./RowRunLists.bend as RowRunLists

def PairZero(pairs: +List<C.ColumnPair>, +row: Nat) -> Type:
  match pairs:
    case Nil{}: Unit
    case Con{C.ColumnPair{left, right}, tail}:
      {C.cell(left, row) == False{} : Bool} & PairZero(tail, row)

def pair_zero_from_heights(+board: G.Board, +sprite: G.Board, +row: Nat,
  +row_high: {Nat.is_le(20n, row) == True{} : Bool}, heights: P.Heights(board)) ->
  PairZero(C.boards(board, sprite), row):
  match board sprite heights:
    case G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y}
      (ha, hb, hc, hd, he, hf, hg, hh, hi, hj):
      (Support.column_bit_false(a, row, A.le_trans(G.height(a), 20n, row, ha, row_high)),
       (Support.column_bit_false(b, row, A.le_trans(G.height(b), 20n, row, hb, row_high)),
       (Support.column_bit_false(c, row, A.le_trans(G.height(c), 20n, row, hc, row_high)),
       (Support.column_bit_false(d, row, A.le_trans(G.height(d), 20n, row, hd, row_high)),
       (Support.column_bit_false(e, row, A.le_trans(G.height(e), 20n, row, he, row_high)),
       (Support.column_bit_false(f, row, A.le_trans(G.height(f), 20n, row, hf, row_high)),
       (Support.column_bit_false(g, row, A.le_trans(G.height(g), 20n, row, hg, row_high)),
       (Support.column_bit_false(h, row, A.le_trans(G.height(h), 20n, row, hh, row_high)),
       (Support.column_bit_false(i, row, A.le_trans(G.height(i), 20n, row, hi, row_high)),
       (Support.column_bit_false(j, row, A.le_trans(G.height(j), 20n, row, hj, row_high)), Unit{}))))))))))

def live_pair_zero(+board: G.Board, +sprite: G.Board, +row: Nat,
  +row_high: {Nat.is_le(20n, row) == True{} : Bool},
  live: {G.is_lost(board) == False{} : Bool}) -> PairZero(C.boards(board, sprite), row):
  match board sprite:
    case G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y}:
      pair_zero_from_heights(board, sprite, row, row_high, Limits.of_board(board, live))

def pair_row_or(+pairs: +List<C.ColumnPair>, +row: Nat,
  zeros: PairZero(pairs, row)) ->
  {C.row_bits(C.unions(pairs), row) == C.row_bits(C.rights(pairs), row) : +List<Bool>}:
  match pairs zeros:
    case Nil{} Unit{}: {==}
    case Con{C.ColumnPair{left, right}, tail} Tuple{left_zero, tail_zeros}:
      +or_bit = Occupancy.cell_or(left, right, row)
      +left_zero_bit = Equal.cong(Bool, Bool,
        value => Bool.or(value, C.cell(right, row)), C.cell(left, row), False{}, left_zero)
      +bit_exact = Equal.trans(Bool,
        C.cell(U32.or(left, right), row), Bool.or(C.cell(left, row), C.cell(right, row)),
        Bool.or(False{}, C.cell(right, row)), or_bit, left_zero_bit)
      +bit_result = Equal.trans(Bool,
        C.cell(U32.or(left, right), row), Bool.or(False{}, C.cell(right, row)), C.cell(right, row),
        bit_exact, {==})
      +tail_exact = pair_row_or(tail, row, tail_zeros)
      +head_step = Equal.cong(Bool, +List<Bool>,
        value => Con{value, C.row_bits(C.unions(tail), row)},
        C.cell(U32.or(left, right), row), C.cell(right, row), bit_result)
      +tail_step = Equal.cong(+List<Bool>, +List<Bool>,
        value => Con{C.cell(right, row), value},
        C.row_bits(C.unions(tail), row), C.row_bits(C.rights(tail), row), tail_exact)
      Equal.trans(+List<Bool>,
        Con{C.cell(U32.or(left, right), row), C.row_bits(C.unions(tail), row)},
        Con{C.cell(right, row), C.row_bits(C.unions(tail), row)},
        Con{C.cell(right, row), C.row_bits(C.rights(tail), row)}, head_step, tail_step)

def board_or_row(+left: G.Board, +right: G.Board, +row: Nat,
  zeros: PairZero(C.boards(left, right), row)) ->
  {C.row_observation(P.or_board(left, right), row) == C.row_observation(right, row) : +List<Bool>}:
  match left right:
    case G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y}:
      pair_row_or(C.boards(G.Board{a, b, c, d, e, f, g, h, i, j},
        G.Board{p, q, r, s, t, u, v, w, x, y}), row, zeros)

def placement_overflow_attributed(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation,
  +column: Nat, +row: Nat,
  live: {G.is_lost(board) == False{} : Bool},
  row_high: {Nat.is_le(20n, row) == True{} : Bool}) ->
  {C.row_observation(G.merge(board, G.shape(piece, rotation), column), row) ==
    C.row_observation(P.sprite(board, G.shape(piece, rotation), column), row) : +List<Bool>}:
  +shape = G.shape(piece, rotation)
  +sprite = P.sprite(board, shape, column)
  zeros = live_pair_zero(board, sprite, row, row_high, live)
  overlay = board_or_row(board, sprite, row, zeros)
  Equal.trans(+List<Bool>,
    C.row_observation(G.merge(board, shape, column), row),
    C.row_observation(P.or_board(board, sprite), row),
    C.row_observation(sprite, row),
    Equal.cong(G.Board, +List<Bool>, value => C.row_observation(value, row),
      G.merge(board, shape, column), P.or_board(board, sprite), Merge.actual(board, shape, column)),
    overlay)

def placement_clear_row_19_is_sprite(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation,
  +column: Nat, +live: {G.is_lost(board) == False{} : Bool},
  +normalized: {G.full_rows(board) == 0 : U32},
  +positive: {Nat.is_le(1n, C.column_count(G.full_rows(G.merge(board, G.shape(piece, rotation), column)))) == True{} : Bool}) ->
  {C.row_observation(GameOccupancy.result(G.clear(4n,
      G.full_rows(G.merge(board, G.shape(piece, rotation), column)),
      G.merge(board, G.shape(piece, rotation), column), 0n,
      U32.is_zero(G.full_rows(G.merge(board, G.shape(piece, rotation), column))))), 19n) ==
    C.row_observation(P.sprite(board, G.shape(piece, rotation), column),
      Nat.add(19n, C.column_count(G.full_rows(G.merge(board, G.shape(piece, rotation), column))))) : +List<Bool>}:
  +shape = G.shape(piece, rotation)
  +merged = G.merge(board, shape, column)
  +mask = G.full_rows(merged)
  +k = C.column_count(mask)
  +source = Nat.add(19n, k)
  source_high = PotentialCount.add_left(19n, 1n, k, positive)
  clear_source = ClearProvenance.placement_row_source(board, piece, rotation, column,
    live, normalized, positive)
  sprite_source = placement_overflow_attributed(board, piece, rotation, column, source,
    live, source_high)
  Equal.trans(+List<Bool>,
    C.row_observation(GameOccupancy.result(G.clear(4n, mask, merged, 0n, U32.is_zero(mask))), 19n),
    C.row_observation(merged, source),
    C.row_observation(P.sprite(board, shape, column), source),
    clear_source, sprite_source)

def successful_row19_from_clear_facts(+parent: G.State, +piece: G.Piece, +rotation: G.Rotation,
  +column: Nat, +next: G.State, +lines: Nat,
  live: {G.is_lost(State.state_board(parent)) == False{} : Bool},
  +normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  positive_lines: {Nat.is_le(1n, lines) == True{} : Bool},
  facts: {State.state_board(next) ==
      InverseGrid.exact_clear_board(State.state_board(parent), piece, rotation, column) : G.Board} &
    {lines == InverseGrid.exact_clear_lines(State.state_board(parent), piece, rotation, column) : Nat}) ->
  {C.row_observation(State.state_board(next), 19n) ==
    C.row_observation(P.sprite(State.state_board(parent), G.shape(piece, rotation), column),
      Nat.add(19n, lines)) : +List<Bool>}:
  match facts:
    case Tuple{+board_eq, +lines_eq}:
      +parent_board = State.state_board(parent)
      +shape = G.shape(piece, rotation)
      +source_count = InverseGrid.exact_clear_lines(parent_board, piece, rotation, column)
      +positive_count = Equal.trans(Bool, Nat.is_le(1n, source_count), Nat.is_le(1n, lines), True{},
        Equal.cong(Nat, Bool, value => Nat.is_le(1n, value), source_count, lines,
          Equal.sym(Nat, lines, source_count, lines_eq)), positive_lines)
      +clear_board = InverseGrid.exact_clear_board(parent_board, piece, rotation, column)
      +row_board = Equal.cong(G.Board, +List<Bool>, value => C.row_observation(value, 19n),
        State.state_board(next), clear_board, board_eq)
      +sprite_row = placement_clear_row_19_is_sprite(parent_board, piece, rotation,
        column, live, normalized, positive_count)
      +source_index = Equal.sym(Nat, lines, source_count, lines_eq)
      +index_row = Equal.cong(Nat, +List<Bool>, value =>
        C.row_observation(P.sprite(parent_board, shape, column), Nat.add(19n, value)),
        source_count, lines, source_index)
      +through_sprite = Equal.trans(+List<Bool>,
        C.row_observation(State.state_board(next), 19n),
        C.row_observation(clear_board, 19n),
        C.row_observation(P.sprite(parent_board, shape, column), Nat.add(19n, source_count)),
        row_board, sprite_row)
      Equal.trans(+List<Bool>,
        C.row_observation(State.state_board(next), 19n),
        C.row_observation(P.sprite(parent_board, shape, column), Nat.add(19n, source_count)),
        C.row_observation(P.sprite(parent_board, shape, column), Nat.add(19n, lines)),
        through_sprite, index_row)

def successful_draw_positive_clear_row_19_is_sprite(+parent: G.State, +piece: G.Piece,
  +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  live: {G.is_lost(State.state_board(parent)) == False{} : Bool},
  +normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  positive_lines: {Nat.is_le(1n, lines) == True{} : Bool},
  accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, lines} : G.Outcome}) ->
  {C.row_observation(State.state_board(next), 19n) ==
    C.row_observation(P.sprite(State.state_board(parent), G.shape(piece, rotation), column),
      Nat.add(19n, lines)) : +List<Bool>}:
  successful_row19_from_clear_facts(parent, piece, rotation, column, next, lines, live, normalized,
    positive_lines, InverseGrid.successful_draw_clear_exact(parent, piece, rotation, column,
      next, lines, normalized, accepted))

def successful_draw_positive_clear_row_19_one_run(+parent: G.State, +piece: G.Piece,
  +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  live: {G.is_lost(State.state_board(parent)) == False{} : Bool},
  +normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  positive_lines: {Nat.is_le(1n, lines) == True{} : Bool},
  accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, lines} : G.Outcome}) ->
  {C.row_at_most_one_run(C.row_observation(State.state_board(next), 19n)) == True{} : Bool}:
  +board = State.state_board(parent)
  +shape = G.shape(piece, rotation)
  +shift = P.landing_shift(G.read_window(column, board), shape)
  +clear_sprite = successful_draw_positive_clear_row_19_is_sprite(parent, piece,
    rotation, column, next, lines, live, normalized, positive_lines, accepted)
  +sprite_run = RowRunLists.canonical_sprite_board_row(piece, rotation, column, shift,
    Nat.add(19n, lines))
  +successor_run = Equal.cong(+List<Bool>, Bool, bits => C.row_at_most_one_run(bits),
    C.row_observation(State.state_board(next), 19n),
    C.row_observation(P.sprite(board, shape, column), Nat.add(19n, lines)), clear_sprite)
  Equal.trans(Bool,
    C.row_at_most_one_run(C.row_observation(State.state_board(next), 19n)),
    C.row_at_most_one_run(C.row_observation(P.sprite(board, shape, column), Nat.add(19n, lines))),
    True{}, successor_run, sprite_run)

def successful_draw_row_19_gap_implies_zero_lines(+parent: G.State, +piece: G.Piece,
  +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  live: {G.is_lost(State.state_board(parent)) == False{} : Bool},
  +normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, lines} : G.Outcome},
  gap: {C.row_at_most_one_run(C.row_observation(State.state_board(next), 19n)) == False{} : Bool}) ->
  {lines == 0n : Nat}:
  match lines:
    case 0n: {==}
    case 1n+p:
      +contiguous = successful_draw_positive_clear_row_19_one_run(parent, piece,
        rotation, column, next, 1n+p, live, normalized, A.zero_le(p), accepted)
      +opposite = Equal.sym(Bool,
        C.row_at_most_one_run(C.row_observation(State.state_board(next), 19n)), False{}, gap)
      Empty.absurd({1n+p == 0n : Nat},
        A.false_true(Equal.trans(Bool, False{},
          C.row_at_most_one_run(C.row_observation(State.state_board(next), 19n)),
          True{}, opposite, contiguous)))

def successful_draw_two_cell_gap_implies_zero_lines(+parent: G.State, +piece: G.Piece,
  +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  +prefix: Nat, +gap: Nat, +suffix: Nat,
  live: {G.is_lost(State.state_board(parent)) == False{} : Bool},
  +normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, lines} : G.Outcome},
  row_shape: {C.row_observation(State.state_board(next), 19n) == C.row_zero_prefix(prefix,
    Con{True{}, C.row_zero_prefix(1n+gap, Con{True{}, C.bool_zeros(suffix)})}) : +List<Bool>}) ->
  {lines == 0n : Nat}:
  +observed = Equal.cong(+List<Bool>, Bool, bits => C.row_at_most_one_run(bits),
    C.row_observation(State.state_board(next), 19n),
    C.row_zero_prefix(prefix, Con{True{}, C.row_zero_prefix(1n+gap,
      Con{True{}, C.bool_zeros(suffix)})}), row_shape)
  +pattern_false = RowRunLists.row_two_cell_gap_not_contiguous(prefix, gap, C.bool_zeros(suffix))
  +gap_false = Equal.trans(Bool,
    C.row_at_most_one_run(C.row_observation(State.state_board(next), 19n)),
    C.row_at_most_one_run(C.row_zero_prefix(prefix, Con{True{}, C.row_zero_prefix(1n+gap,
      Con{True{}, C.bool_zeros(suffix)})})),
    False{}, observed, pattern_false)
  successful_draw_row_19_gap_implies_zero_lines(parent, piece, rotation, column, next, lines,
    live, normalized, accepted, gap_false)
