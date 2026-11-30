import Base
import ../Tetris/Game.bend as G
import ../Tetris/InverseGrid.bend as I
import ../Tetris/Placement.bend as P
import ../Tetris/Policy.bend as Policy
import ../Tetris/Predecessor.bend as Predecessor
import ../Tetris/State.bend as State
import ../Tetris/Submasks.bend as Masks
import ../Tetris/ParentRestore.bend as Restore
import ../Tetris/Occupancy.bend as O
import ../Tetris/Cells.bend as C
import ./Arithmetic.bend as A
import ./GameHistory.bend as GameHistory
import ./Predecessor.bend as Catalog
import ./Shift.bend as Shift
import ./Submasks.bend as Submasks
import ./ParentRestore.bend as ParentRestore
import ./Subset.bend as Subset
import ./Budget.bend as Budget
import ./Order.bend as Order
import ./FullClear.bend as FullClear
import ./Bag.bend as Bag
import ./Merge.bend as Merge

def outcome_board(outcome: G.Outcome) -> G.Board:
  match outcome:
    case G.Invalid{}: G.empty()
    case G.TopOut{}: G.empty()
    case G.Played{G.State{board, remaining}, lines}: board

def outcome_lines(outcome: G.Outcome) -> Nat:
  match outcome:
    case G.Invalid{}: 0n
    case G.TopOut{}: 0n
    case G.Played{state, lines}: lines

def clear_count_exact(+original: G.Board, +mask: U32, cleared: G.Board & Nat,
  complete: FullClear.Complete(original, mask, 0n, cleared)) ->
  {State.lines(cleared) == C.column_count(mask) : Nat}:
  match cleared complete:
    case Tuple{+board, +count} Tuple{no_full, Tuple{board_match, Tuple{count_exact, cells_exact}}}:
      count_exact

def classify_clear_success(+board: G.Board, remaining: U32, +count: Nat, lost: Bool,
  +next: G.State, +lines: Nat,
  +accepted: {State.classify(board, remaining, count, lost) == G.Played{next, lines} : G.Outcome}) ->
  {State.state_board(next) == board : G.Board} & {lines == count : Nat}:
  match lost next:
    case True{} G.State{next_board, next_remaining}:
      Empty.absurd({State.state_board(G.State{next_board, next_remaining}) == board : G.Board} & {lines == count : Nat},
        A.false_true(Equal.cong(G.Outcome, Bool, value => GameHistory.played(value),
          G.TopOut{}, G.Played{G.State{next_board, next_remaining}, lines}, accepted)))
    case False{} G.State{+next_board, +next_remaining}:
      +board_eq = Equal.cong(G.Outcome, G.Board, value => outcome_board(value),
        G.Played{G.State{board, remaining}, count}, G.Played{G.State{next_board, next_remaining}, lines}, accepted)
      +lines_eq = Equal.cong(G.Outcome, Nat, value => outcome_lines(value),
        G.Played{G.State{board, remaining}, count}, G.Played{G.State{next_board, next_remaining}, lines}, accepted)
      (Equal.sym(G.Board, board, next_board, board_eq), Equal.sym(Nat, count, lines, lines_eq))

def state_after_clear_success(remaining: U32, cleared: G.Board & Nat, +next: G.State, +lines: Nat,
  +accepted: {State.after_clear(remaining, cleared) == G.Played{next, lines} : G.Outcome}) ->
  {State.state_board(next) == O.result(cleared) : G.Board} & {lines == State.lines(cleared) : Nat}:
  match cleared:
    case Tuple{+board, +count}:
      classify_clear_success(board, remaining, count, State.overflow(board), next, lines, accepted)

def placement_clear_facts(+mask: U32, +board: G.Board, +shape: G.Shape, +column: Nat,
  +next: G.State, +lines: Nat,
  facts: {State.state_board(next) == O.result(G.clear(4n, mask, G.merge(board, shape, column), 0n, U32.is_zero(mask))) : G.Board} &
    {lines == State.lines(G.clear(4n, mask, G.merge(board, shape, column), 0n, U32.is_zero(mask))) : Nat},
  count_eq: {State.lines(G.clear(4n, mask, G.merge(board, shape, column), 0n, U32.is_zero(mask))) == C.column_count(mask) : Nat}) ->
  {State.state_board(next) == O.result(G.clear(4n, mask, G.merge(board, shape, column), 0n, U32.is_zero(mask))) : G.Board} &
  {lines == C.column_count(mask) : Nat}:
  match facts:
    case Tuple{+board_eq, +line_eq}:
      (board_eq, Equal.trans(Nat, lines,
        State.lines(G.clear(4n, mask, G.merge(board, shape, column), 0n, U32.is_zero(mask))),
        C.column_count(mask), line_eq, count_eq))

def state_after_placement_success(+board: G.Board, +remaining: U32, +shape: G.Shape, +column: Nat,
  valid: Bool, fits: {valid == True{} : Bool}, +next: G.State, +lines: Nat,
  +accepted: {State.after_placement(board, remaining, shape, column, valid) == G.Played{next, lines} : G.Outcome},
  complete: FullClear.Complete(G.merge(board, shape, column), G.full_rows(G.merge(board, shape, column)), 0n,
    G.clear(4n, G.full_rows(G.merge(board, shape, column)), G.merge(board, shape, column), 0n,
      U32.is_zero(G.full_rows(G.merge(board, shape, column)))))) ->
  {State.state_board(next) == O.result(G.clear(4n, G.full_rows(G.merge(board, shape, column)),
    G.merge(board, shape, column), 0n, U32.is_zero(G.full_rows(G.merge(board, shape, column))))) : G.Board} &
  {lines == C.column_count(G.full_rows(G.merge(board, shape, column))) : Nat}:
  +accepted_true = Equal.trans(G.Outcome,
    State.after_placement(board, remaining, shape, column, True{}),
    State.after_placement(board, remaining, shape, column, valid), G.Played{next, lines},
    Equal.cong(Bool, G.Outcome, flag => State.after_placement(board, remaining, shape, column, flag),
      True{}, valid, Equal.sym(Bool, valid, True{}, fits)),
    accepted)
  +mask = G.full_rows(G.merge(board, shape, column))
  placement_clear_facts(mask, board, shape, column, next, lines,
    state_after_clear_success(remaining,
      G.clear(4n, mask, G.merge(board, shape, column), 0n, U32.is_zero(mask)), next, lines, accepted_true),
    clear_count_exact(G.merge(board, shape, column), mask,
      G.clear(4n, mask, G.merge(board, shape, column), 0n, U32.is_zero(mask)), complete))

def expected_shape_clear_success(+board: G.Board, +remaining: U32, +shape: G.Shape, +column: Nat,
  +next: G.State, +lines: Nat,
  fits: {Nat.is_le(column, Nat.sub(10n, P.shape_width(shape))) == True{} : Bool},
  accepted: {State.expected_shape(board, remaining, shape, column) == G.Played{next, lines} : G.Outcome},
  complete: FullClear.Complete(G.merge(board, shape, column), G.full_rows(G.merge(board, shape, column)), 0n,
    G.clear(4n, G.full_rows(G.merge(board, shape, column)), G.merge(board, shape, column), 0n,
      U32.is_zero(G.full_rows(G.merge(board, shape, column)))))) ->
  {State.state_board(next) == O.result(G.clear(4n, G.full_rows(G.merge(board, shape, column)),
    G.merge(board, shape, column), 0n, U32.is_zero(G.full_rows(G.merge(board, shape, column))))) : G.Board} &
  {lines == C.column_count(G.full_rows(G.merge(board, shape, column))) : Nat}:
  match shape:
    case G.Shape{+a, +b, +c, +d, +width}:
      state_after_placement_success(board, remaining, G.Shape{a, b, c, d, width}, column,
        Nat.is_le(column, Nat.sub(10n, width)), fits, next, lines, accepted, complete)

# Acceptance proves the actual width check, even for otherwise arbitrary raw turns.
def play_if_fits(+board: G.Board,+remaining: U32,+shape: G.Shape,+column: Nat,valid: Bool,+next: G.State,+lines: Nat,
  accepted: {G.play_if(board,remaining,shape,column,valid) == G.Played{next,lines} : G.Outcome}) -> {valid == True{} : Bool}:
  match valid:
    case False{}:
      Empty.absurd({False{} == True{} : Bool},A.false_true(Equal.cong(G.Outcome,Bool,value => GameHistory.played(value),G.Invalid{},G.Played{next,lines},accepted)))
    case True{}: {==}

def play_shape_fits(+board: G.Board,+remaining: U32,+shape: G.Shape,+column: Nat,+next: G.State,+lines: Nat,
  accepted: {G.play_shape(board,remaining,shape,column) == G.Played{next,lines} : G.Outcome}) ->
  {Nat.is_le(column,Nat.sub(10n,P.shape_width(shape))) == True{} : Bool}:
  match shape:
    case G.Shape{+a,+b,+c,+d,+width}:
      play_if_fits(board,remaining,G.Shape{a,b,c,d,width},column,Nat.is_le(column,Nat.sub(10n,width)),next,lines,accepted)

def turn_clear_success(+board: G.Board, +remaining: U32, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +next: G.State, +lines: Nat, normalized: {G.full_rows(board) == 0 : U32},
  +accepted: {G.play(G.Turn{board, remaining, piece}, rotation, column) == G.Played{next, lines} : G.Outcome}) ->
  {State.state_board(next) == O.result(G.clear(4n, G.full_rows(G.merge(board, G.shape(piece, rotation), column)),
      G.merge(board, G.shape(piece, rotation), column), 0n,
      U32.is_zero(G.full_rows(G.merge(board, G.shape(piece, rotation), column))))) : G.Board} &
  {lines == C.column_count(G.full_rows(G.merge(board, G.shape(piece, rotation), column))) : Nat}:
  +shape = G.shape(piece, rotation)
  +model = Order.play_model(G.Turn{board, remaining, piece}, rotation, column)
  +expected = Equal.trans(G.Outcome,
    State.expected_play(G.Turn{board, remaining, piece}, rotation, column),
    G.play(G.Turn{board, remaining, piece}, rotation, column), G.Played{next, lines},
    Equal.sym(G.Outcome, G.play(G.Turn{board, remaining, piece}, rotation, column),
      State.expected_play(G.Turn{board, remaining, piece}, rotation, column), model),
    accepted)
  +fits = play_shape_fits(board, remaining, shape, column, next, lines, accepted)
  expected_shape_clear_success(board, remaining, shape, column, next, lines, fits, expected,
    Budget.clear_exact(board, shape, column, normalized))

def exact_clear_board(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat) -> G.Board:
  O.result(G.clear(4n, G.full_rows(G.merge(board, G.shape(piece, rotation), column)),
    G.merge(board, G.shape(piece, rotation), column), 0n,
    U32.is_zero(G.full_rows(G.merge(board, G.shape(piece, rotation), column)))))

def exact_clear_lines(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat) -> Nat:
  C.column_count(G.full_rows(G.merge(board, G.shape(piece, rotation), column)))

def transport_turn_clear_success(+board: G.Board, +piece: G.Piece, +actual: G.Board, +current: G.Piece,
  +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  +same_board: {actual == board : G.Board}, +same_piece: {current == piece : G.Piece},
  facts: {State.state_board(next) == exact_clear_board(actual, current, rotation, column) : G.Board} &
    {lines == exact_clear_lines(actual, current, rotation, column) : Nat}) ->
  {State.state_board(next) == exact_clear_board(board, piece, rotation, column) : G.Board} &
  {lines == exact_clear_lines(board, piece, rotation, column) : Nat}:
  match facts:
    case Tuple{+board_eq, +lines_eq}:
      +board_actual_to_parent = Equal.cong(G.Board, G.Board,
        value => exact_clear_board(value, current, rotation, column), actual, board, same_board)
      +board_parent_to_piece = Equal.cong(G.Piece, G.Board,
        value => exact_clear_board(board, value, rotation, column), current, piece, same_piece)
      +board_parent = Equal.trans(G.Board, State.state_board(next),
        exact_clear_board(actual, current, rotation, column),
        exact_clear_board(board, current, rotation, column), board_eq, board_actual_to_parent)
      +board_exact = Equal.trans(G.Board, State.state_board(next),
        exact_clear_board(board, current, rotation, column),
        exact_clear_board(board, piece, rotation, column), board_parent, board_parent_to_piece)
      +lines_actual_to_parent = Equal.cong(G.Board, Nat,
        value => exact_clear_lines(value, current, rotation, column), actual, board, same_board)
      +lines_parent_to_piece = Equal.cong(G.Piece, Nat,
        value => exact_clear_lines(board, value, rotation, column), current, piece, same_piece)
      +lines_parent = Equal.trans(Nat, lines, exact_clear_lines(actual, current, rotation, column),
        exact_clear_lines(board, current, rotation, column), lines_eq, lines_actual_to_parent)
      +lines_exact = Equal.trans(Nat, lines, exact_clear_lines(board, current, rotation, column),
        exact_clear_lines(board, piece, rotation, column), lines_parent, lines_parent_to_piece)
      (board_exact, lines_exact)

def DrawCurrent(+piece: G.Piece, drawn: Maybe<&2, G.Turn>) -> Type:
  match drawn:
    case None{}: Unit
    case Some{G.Turn{actual, remaining, current}}: {current == piece : G.Piece}

def draw_current(+board: G.Board, +piece: G.Piece, +drawn: Maybe<&2, G.Turn>,
  effect: State.DrawEffect(board, piece, drawn)) -> DrawCurrent(piece, drawn):
  match drawn:
    case None{}: Unit{}
    case Some{G.Turn{actual, remaining, current}}:
      (same_board, current_same, removed) = effect
      current_same

def drawn_placement_fits(+piece: G.Piece, +drawn: Maybe<&2, G.Turn>,
  +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  same: DrawCurrent(piece, drawn),
  accepted: {State.play_draw(drawn, rotation, column) == G.Played{next, lines} : G.Outcome}) ->
  {Nat.is_le(column, Nat.sub(10n, P.shape_width(G.shape(piece, rotation)))) == True{} : Bool}:
  match drawn:
    case None{}:
      Empty.absurd({Nat.is_le(column, Nat.sub(10n, P.shape_width(G.shape(piece, rotation)))) == True{} : Bool},
        A.false_true(Equal.cong(G.Outcome, Bool, value => GameHistory.played(value),
          G.Invalid{}, G.Played{next, lines}, accepted)))
    case Some{G.Turn{board, remaining, +current}}:
      %same : {Nat.is_le(column, Nat.sub(10n, P.shape_width(G.shape(_, rotation)))) == True{} : Bool}
      play_shape_fits(board, remaining, G.shape(current, rotation), column, next, lines, accepted)

def successful_draw_fits(+parent: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +next: G.State, +lines: Nat,
  accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, lines} : G.Outcome}) ->
  {Nat.is_le(column, Nat.sub(10n, P.shape_width(G.shape(piece, rotation)))) == True{} : Bool}:
  match parent:
    case G.State{+board, +mask}:
      +drawn = G.draw(G.State{board, mask}, piece)
      drawn_placement_fits(piece, drawn, rotation, column, next, lines,
        draw_current(board, piece, drawn, Bag.draw_effect(board, mask, piece)), accepted)

def drawn_turn_clear_success(+board: G.Board, +piece: G.Piece, +drawn: Maybe<&2, G.Turn>,
  drawn_board: GameHistory.DrawBoard(board, drawn), same_piece: DrawCurrent(piece, drawn),
  +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  normalized: {G.full_rows(board) == 0 : U32},
  +accepted: {State.play_draw(drawn, rotation, column) == G.Played{next, lines} : G.Outcome}) ->
  {State.state_board(next) == exact_clear_board(board, piece, rotation, column) : G.Board} &
  {lines == exact_clear_lines(board, piece, rotation, column) : Nat}:
  match drawn:
    case None{}:
      Empty.absurd(
        {State.state_board(next) == exact_clear_board(board, piece, rotation, column) : G.Board} &
          {lines == exact_clear_lines(board, piece, rotation, column) : Nat},
        A.false_true(Equal.cong(G.Outcome, Bool, value => GameHistory.played(value),
          G.Invalid{}, G.Played{next, lines}, accepted)))
    case Some{G.Turn{+actual, +remaining, +current}}:
      +same_board = {drawn_board : {actual == board : G.Board}}
      +actual_normalized = Equal.trans(U32, G.full_rows(actual), G.full_rows(board), 0,
        Equal.cong(G.Board, U32, value => G.full_rows(value), actual, board, same_board), normalized)
      transport_turn_clear_success(board, piece, actual, current, rotation, column, next, lines,
        same_board, same_piece,
        turn_clear_success(actual, remaining, current, rotation, column, next, lines,
          actual_normalized, accepted))

def successful_draw_clear_exact(+parent: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +next: G.State, +lines: Nat,
  normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  +accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, lines} : G.Outcome}) ->
  {State.state_board(next) == exact_clear_board(State.state_board(parent), piece, rotation, column) : G.Board} &
  {lines == exact_clear_lines(State.state_board(parent), piece, rotation, column) : Nat}:
  match parent:
    case G.State{+board, +remaining}:
      +drawn = G.draw(parent, piece)
      drawn_board = GameHistory.draw_board(board, piece, drawn,
        Bag.draw_effect(board, remaining, piece))
      drawn_turn_clear_success(board, piece, drawn, drawn_board,
        draw_current(board, piece, drawn, Bag.draw_effect(board, remaining, piece)), rotation, column,
        next, lines, normalized, accepted)

def clear_result_zero_mask(+board: G.Board, +mask: U32, mask_zero: {mask == 0 : U32}) ->
  {O.result(G.clear(4n, mask, board, 0n, U32.is_zero(mask))) == board : G.Board}:
  +clear_exact = Equal.cong(U32, G.Board & Nat,
    value => G.clear(4n, value, board, 0n, U32.is_zero(value)), mask, 0, mask_zero)
  +board_exact = Equal.cong(G.Board & Nat, G.Board, value => O.result(value),
    G.clear(4n, mask, board, 0n, U32.is_zero(mask)),
    G.clear(4n, 0, board, 0n, U32.is_zero(0)), clear_exact)
  Equal.trans(G.Board, O.result(G.clear(4n, mask, board, 0n, U32.is_zero(mask))),
    O.result(G.clear(4n, 0, board, 0n, U32.is_zero(0))), board, board_exact, {==})

def successful_zero_clear_from_exact(+parent: G.State, +piece: G.Piece, +rotation: G.Rotation,
  +column: Nat, +next: G.State,
  facts: {State.state_board(next) == exact_clear_board(State.state_board(parent), piece, rotation, column) : G.Board} &
    {0n == exact_clear_lines(State.state_board(parent), piece, rotation, column) : Nat}) ->
  {G.full_rows(G.merge(State.state_board(parent), G.shape(piece, rotation), column)) == 0 : U32} &
  {State.state_board(next) == G.merge(State.state_board(parent), G.shape(piece, rotation), column) : G.Board}:
  match facts:
    case Tuple{+board_eq, +count_eq}:
      +board = State.state_board(parent)
      +shape = G.shape(piece, rotation)
      +merged = G.merge(board, shape, column)
      +mask = G.full_rows(merged)
      +mask_zero = FullClear.count_zero(mask, Equal.sym(Nat, 0n, C.column_count(mask), count_eq))
      +clear_zero = clear_result_zero_mask(merged, mask, mask_zero)
      (mask_zero, Equal.trans(G.Board, State.state_board(next), exact_clear_board(board, piece, rotation, column),
        merged, board_eq, clear_zero))

def successful_zero_clear(+parent: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +next: G.State, normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  +accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, 0n} : G.Outcome}) ->
  {G.full_rows(G.merge(State.state_board(parent), G.shape(piece, rotation), column)) == 0 : U32} &
  {State.state_board(next) == G.merge(State.state_board(parent), G.shape(piece, rotation), column) : G.Board}:
  successful_zero_clear_from_exact(parent, piece, rotation, column, next,
    successful_draw_clear_exact(parent, piece, rotation, column, next, 0n, normalized, accepted))

def successful_zero_clear_union_from_merge(+parent: G.State, +piece: G.Piece, +rotation: G.Rotation,
  +column: Nat, +next: G.State,
  child_merge: {State.state_board(next) == G.merge(State.state_board(parent), G.shape(piece, rotation), column) : G.Board}) ->
  {State.state_board(next) == P.or_board(State.state_board(parent),
    P.sprite(State.state_board(parent), G.shape(piece, rotation), column)) : G.Board}:
  +board = State.state_board(parent)
  +shape = G.shape(piece, rotation)
  Equal.trans(G.Board, State.state_board(next), G.merge(board, shape, column),
    P.or_board(board, P.sprite(board, shape, column)), child_merge, Merge.actual(board, shape, column))

def successful_zero_clear_union(+parent: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +next: G.State, normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  +accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, 0n} : G.Outcome}) ->
  {State.state_board(next) == P.or_board(State.state_board(parent),
    P.sprite(State.state_board(parent), G.shape(piece, rotation), column)) : G.Board}:
  successful_zero_clear_union_from_merge(parent, piece, rotation, column, next,
    Pair.snd(
      {G.full_rows(G.merge(State.state_board(parent), G.shape(piece, rotation), column)) == 0 : U32},
      {State.state_board(next) == G.merge(State.state_board(parent), G.shape(piece, rotation), column) : G.Board},
      successful_zero_clear(parent, piece, rotation, column, next, normalized, accepted)))

def positive_width(+piece: G.Piece,+rotation: G.Rotation) -> {Nat.is_le(1n,P.shape_width(G.shape(piece,rotation))) == True{} : Bool}:
  match piece rotation:
    case G.O{} G.R0{}: {==}
    case G.O{} G.R90{}: {==}
    case G.O{} G.R180{}: {==}
    case G.O{} G.R270{}: {==}
    case G.I{} G.R0{}: {==}
    case G.I{} G.R90{}: {==}
    case G.I{} G.R180{}: {==}
    case G.I{} G.R270{}: {==}
    case G.S{} G.R0{}: {==}
    case G.S{} G.R90{}: {==}
    case G.S{} G.R180{}: {==}
    case G.S{} G.R270{}: {==}
    case G.Z{} G.R0{}: {==}
    case G.Z{} G.R90{}: {==}
    case G.Z{} G.R180{}: {==}
    case G.Z{} G.R270{}: {==}
    case G.T{} G.R0{}: {==}
    case G.T{} G.R90{}: {==}
    case G.T{} G.R180{}: {==}
    case G.T{} G.R270{}: {==}
    case G.L{} G.R0{}: {==}
    case G.L{} G.R90{}: {==}
    case G.L{} G.R180{}: {==}
    case G.L{} G.R270{}: {==}
    case G.J{} G.R0{}: {==}
    case G.J{} G.R90{}: {==}
    case G.J{} G.R180{}: {==}
    case G.J{} G.R270{}: {==}

def width_limit(+width: Nat,positive: {Nat.is_le(1n,width) == True{} : Bool}) -> {Nat.is_le(Nat.sub(10n,width),9n) == True{} : Bool}:
  match width:
    case 0n: Empty.absurd({Nat.is_le(10n,9n) == True{} : Bool},A.false_true(positive))
    case 1n+p: A.sub_le(9n,p)

def column_bound(+board: G.Board,+remaining: U32,+piece: G.Piece,+rotation: G.Rotation,+column: Nat,+next: G.State,+lines: Nat,
  accepted: {G.play(G.Turn{board,remaining,piece},rotation,column) == G.Played{next,lines} : G.Outcome}) -> {Nat.is_le(column,9n) == True{} : Bool}:
  A.le_trans(column,Nat.sub(10n,P.shape_width(G.shape(piece,rotation))),9n,
    play_shape_fits(board,remaining,G.shape(piece,rotation),column,next,lines,accepted),width_limit(P.shape_width(G.shape(piece,rotation)),positive_width(piece,rotation)))

def successful_catalog(+board: G.Board,+remaining: U32,+piece: G.Piece,+rotation: G.Rotation,+column: Nat,+next: G.State,+lines: Nat,
  accepted: {G.play(G.Turn{board,remaining,piece},rotation,column) == G.Played{next,lines} : G.Outcome}) ->
  Predecessor.ActionMember(Policy.AtlasMove{rotation,column},I.actions()):
  Catalog.catalog_contains(rotation,column,column_bound(board,remaining,piece,rotation,column,next,lines,accepted))

# The grid covers actual live shifts; its endpoints are not inferred from child height.
def empty_ceiling(+piece: G.Piece,+rotation: G.Rotation) -> {Nat.is_le(P.empty_shift(G.shape(piece,rotation)),31n) == True{} : Bool}:
  match piece rotation:
    case G.O{} G.R0{}: {==}
    case G.O{} G.R90{}: {==}
    case G.O{} G.R180{}: {==}
    case G.O{} G.R270{}: {==}
    case G.I{} G.R0{}: {==}
    case G.I{} G.R90{}: {==}
    case G.I{} G.R180{}: {==}
    case G.I{} G.R270{}: {==}
    case G.S{} G.R0{}: {==}
    case G.S{} G.R90{}: {==}
    case G.S{} G.R180{}: {==}
    case G.S{} G.R270{}: {==}
    case G.Z{} G.R0{}: {==}
    case G.Z{} G.R90{}: {==}
    case G.Z{} G.R180{}: {==}
    case G.Z{} G.R270{}: {==}
    case G.T{} G.R0{}: {==}
    case G.T{} G.R90{}: {==}
    case G.T{} G.R180{}: {==}
    case G.T{} G.R270{}: {==}
    case G.L{} G.R0{}: {==}
    case G.L{} G.R90{}: {==}
    case G.L{} G.R180{}: {==}
    case G.L{} G.R270{}: {==}
    case G.J{} G.R0{}: {==}
    case G.J{} G.R90{}: {==}
    case G.J{} G.R180{}: {==}
    case G.J{} G.R270{}: {==}

def shift_member(+value: Nat,lower: {Nat.is_le(8n,value) == True{} : Bool},upper: {Nat.is_le(value,31n) == True{} : Bool}) -> I.ShiftMember(value,I.shifts()):
  match value:
    case 0n: Empty.absurd(I.ShiftMember(0n,I.shifts()),A.false_true(lower))
    case 1n: Empty.absurd(I.ShiftMember(1n,I.shifts()),A.false_true(lower))
    case 2n: Empty.absurd(I.ShiftMember(2n,I.shifts()),A.false_true(lower))
    case 3n: Empty.absurd(I.ShiftMember(3n,I.shifts()),A.false_true(lower))
    case 4n: Empty.absurd(I.ShiftMember(4n,I.shifts()),A.false_true(lower))
    case 5n: Empty.absurd(I.ShiftMember(5n,I.shifts()),A.false_true(lower))
    case 6n: Empty.absurd(I.ShiftMember(6n,I.shifts()),A.false_true(lower))
    case 7n: Empty.absurd(I.ShiftMember(7n,I.shifts()),A.false_true(lower))
    case 8n: Inl{{==}}
    case 9n: Inr{Inl{{==}}}
    case 10n: Inr{Inr{Inl{{==}}}}
    case 11n: Inr{Inr{Inr{Inl{{==}}}}}
    case 12n: Inr{Inr{Inr{Inr{Inl{{==}}}}}}
    case 13n: Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}
    case 14n: Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}
    case 15n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}
    case 16n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}
    case 17n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}
    case 18n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}
    case 19n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}
    case 20n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}
    case 21n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}
    case 22n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}
    case 23n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}
    case 24n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}
    case 25n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}
    case 26n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}
    case 27n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}
    case 28n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}
    case 29n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}
    case 30n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}
    case 31n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}
    case 32n+p: Empty.absurd(I.ShiftMember(32n+p,I.shifts()),A.false_true(upper))

def shift_lift(+value: Nat,+ceiling: Nat,bounds: {Nat.is_le(8n,value) == True{} : Bool} & {Nat.is_le(value,ceiling) == True{} : Bool},
  limit: {Nat.is_le(ceiling,31n) == True{} : Bool}) -> I.ShiftMember(value,I.shifts()):
  match bounds:
    case (lower,upper): shift_member(value,lower,A.le_trans(value,ceiling,31n,upper,limit))

def live_shift(+board: G.Board,+piece: G.Piece,+rotation: G.Rotation,+column: Nat,live: {G.is_lost(board) == False{} : Bool}) ->
  I.ShiftMember(P.landing_shift(G.read_window(column,board),G.shape(piece,rotation)),I.shifts()):
  shift_lift(P.landing_shift(G.read_window(column,board),G.shape(piece,rotation)),P.empty_shift(G.shape(piece,rotation)),
    Shift.live_bounds(board,G.shape(piece,rotation),column,live),empty_ceiling(piece,rotation))

def mask_bridge(+board: G.Board,+piece: G.Piece,+rotation: G.Rotation,+column: Nat) ->
  {I.masks(piece,Policy.AtlasMove{rotation,column},P.landing_shift(G.read_window(column,board),G.shape(piece,rotation))) == Masks.actual(board,G.shape(piece,rotation),column) : +List<U32>}:
  {==}

# Mapping one mask witness produces a witness for the reconstructed parent board.
def mapped_member(+removed: +List<U32>,+child: G.Board,+sprite: G.Board,+parent: G.Board,+mask: U32,
  member: Masks.Member(mask,removed),recovered: {Restore.restore(child,mask,sprite) == parent : G.Board}) ->
  I.BoardMember(parent,I.restore_all(child,sprite,removed)):
  match removed:
    case Nil{}: Empty.absurd(I.BoardMember(parent,I.restore_all(child,sprite,Nil{})),member)
    case Con{+head,+tail}:
      match member:
        case Inl{same}:
          Inl{Equal.trans(G.Board,parent,Restore.restore(child,mask,sprite),Restore.restore(child,head,sprite),
            Equal.sym(G.Board,Restore.restore(child,mask,sprite),parent,recovered),
            Equal.cong(U32,G.Board,value => Restore.restore(child,value,sprite),mask,head,same))}
        case Inr{rest}: Inr{mapped_member(tail,child,sprite,parent,mask,rest,recovered)}

def actual_mask(+board: G.Board,+piece: G.Piece,+rotation: G.Rotation,+column: Nat,normalized: {G.full_rows(board) == 0 : U32}) ->
  Masks.Member(G.full_rows(G.merge(board,G.shape(piece,rotation),column)),I.masks(piece,Policy.AtlasMove{rotation,column},P.landing_shift(G.read_window(column,board),G.shape(piece,rotation)))):
  %Equal.sym(+List<U32>,I.masks(piece,Policy.AtlasMove{rotation,column},P.landing_shift(G.read_window(column,board),G.shape(piece,rotation))),Masks.actual(board,G.shape(piece,rotation),column),mask_bridge(board,piece,rotation,column)) :
    Masks.Member(G.full_rows(G.merge(board,G.shape(piece,rotation),column)),_)
  Submasks.actual_complete(board,G.shape(piece,rotation),column,normalized)

def bucket_contains(+board: G.Board,+remaining: U32,+piece: G.Piece,+rotation: G.Rotation,+column: Nat,+next: G.State,+lines: Nat,
  live: {G.is_lost(board) == False{} : Bool},+normalized: {G.full_rows(board) == 0 : U32},
  accepted: {G.play(G.Turn{board,remaining,piece},rotation,column) == G.Played{next,lines} : G.Outcome}) ->
  I.BoardMember(board,I.parents(State.state_board(next),piece,Policy.AtlasMove{rotation,column},P.landing_shift(G.read_window(column,board),G.shape(piece,rotation)))):
  +shape = G.shape(piece,rotation)
  +move: Policy.AtlasMove = Policy.AtlasMove{rotation,column}
  +shift = P.landing_shift(G.read_window(column,board),shape)
  +child = State.state_board(next)
  +mask = G.full_rows(G.merge(board,shape,column))
  mapped_member(I.masks(piece,move,shift),child,I.sprite(piece,move,shift),board,mask,actual_mask(board,piece,rotation,column,normalized),
    ParentRestore.successful(board,remaining,piece,rotation,column,next,lines,live,normalized,accepted))

def covered(+board: G.Board,+remaining: U32,+piece: G.Piece,+rotation: G.Rotation,+column: Nat,+next: G.State,+lines: Nat,
  +live: {G.is_lost(board) == False{} : Bool},normalized: {G.full_rows(board) == 0 : U32},
  +accepted: {G.play(G.Turn{board,remaining,piece},rotation,column) == G.Played{next,lines} : G.Outcome}) ->
  I.Covered(State.state_board(next),piece,board,Policy.AtlasMove{rotation,column},P.landing_shift(G.read_window(column,board),G.shape(piece,rotation))):
  (successful_catalog(board,remaining,piece,rotation,column,next,lines,accepted),live_shift(board,piece,rotation,column,live),
    bucket_contains(board,remaining,piece,rotation,column,next,lines,live,normalized,accepted))

# Bound one independently schedulable bucket; no flat carrier is allocated.
def restore_length(+removed: +List<U32>,+child: G.Board,+sprite: G.Board) ->
  {List.length(&2,G.Board,I.restore_all(child,sprite,removed)) == List.length(&2,U32,removed) : Nat}:
  match removed:
    case Nil{}: {==}
    case Con{head,+tail}:
      Equal.cong(Nat,Nat,value => 1n+value,List.length(&2,G.Board,I.restore_all(child,sprite,tail)),List.length(&2,U32,tail),restore_length(tail,child,sprite))

def bucket_bound(+child: G.Board,+piece: G.Piece,+move: Policy.AtlasMove,+shift: Nat) ->
  {Nat.is_le(List.length(&2,G.Board,I.parents(child,piece,move,shift)),16n) == True{} : Bool}:
  +band = U32.shrn(4026531840,shift)
  +sprite = I.sprite(piece,move,shift)
  +allowed = U32.and(band,O.rows(sprite))
  %Equal.sym(Nat,List.length(&2,G.Board,I.restore_all(child,sprite,Masks.masks(allowed))),List.length(&2,U32,Masks.masks(allowed)),restore_length(Masks.masks(allowed),child,sprite)) :
    {Nat.is_le(_,16n) == True{} : Bool}
  %Equal.sym(Nat,List.length(&2,U32,Masks.masks(allowed)),Nat.pow(2n,C.column_count(allowed)),Submasks.size(allowed)) :
    {Nat.is_le(_,16n) == True{} : Bool}
  Submasks.pow_bound(C.column_count(allowed),A.le_trans(C.column_count(allowed),C.column_count(band),4n,
    Subset.u32_count(allowed,band,Submasks.u32_projection(band,O.rows(sprite))),Budget.band_count(shift)))
