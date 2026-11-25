import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/State.bend as State
import ../Tetris/Return.bend as R
import ../Tetris/ReturnSearch.bend as S
import ../Tetris/ReturnDeficit.bend as D
import ../Tetris/Occupancy.bend as O
import ../Tetris/Solid.bend as SolidSpec
import ./Arithmetic.bend as A
import ./BoardHeight.bend as Height
import ./Conservation.bend as Conservation
import ./Equality.bend as E
import ./FullClear.bend as FullClear
import ./PotentialCount.bend as Bounds
import ./Policy.bend as PolicyProof
import ./ReturnSearch.bend as ReturnProof
import ./ReturnDeficitCount.bend as Count
import ./Solid.bend as Solid

def no_strict(+lo: Nat, +hi: Nat, ordered: {Nat.is_le(lo, hi) == True{} : Bool}) ->
  {Nat.is_lt(hi, lo) == False{} : Bool}:
  match lo hi:
    case 0n 0n: {==}
    case 0n 1n+rest: {==}
    case 1n+more 0n: Empty.absurd({True{} == False{} : Bool}, A.false_true(ordered))
    case 1n+more 1n+rest: no_strict(more, rest, ordered)

def predecessor(+height: Nat, +lines: Nat, bound: {Nat.is_le(height, 1n+lines) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(height, 1n), lines) == True{} : Bool}:
  match height:
    case 0n: A.zero_le(lines)
    case 1n: A.zero_le(lines)
    case 2n+more: bound

def times_ten(+lo: Nat, +hi: Nat, ordered: {Nat.is_le(lo, hi) == True{} : Bool}) ->
  {Nat.is_le(Nat.mul(lo, 10n), Nat.mul(hi, 10n)) == True{} : Bool}:
  match lo hi:
    case 0n _: A.zero_le(Nat.mul(hi, 10n))
    case 1n+more 0n: Empty.absurd({False{} == True{} : Bool}, A.false_true(ordered))
    case 1n+more 1n+rest: Bounds.add_left(10n, Nat.mul(more, 10n), Nat.mul(rest, 10n), times_ten(more, rest, ordered))

def target_height(+state: G.State, +low: {S.low_boundary(state) == True{} : Bool}) ->
  {Nat.is_le(R.board_height(State.state_board(state)), 1n) == True{} : Bool}:
  match state:
    case G.State{+board, +bag}:
      +after : G.State = G.State{board, bag}
      E.and_right(U32.is_zero(bag), Nat.is_le(R.board_height(board), 1n),
        Equal.trans(Bool, R.boundary(1n, after), S.low_boundary(after), True{},
          Equal.sym(Bool, S.low_boundary(after), R.boundary(1n, after), ReturnProof.boundary_filter(after)), low))

def clear_minimum(+before: Nat, +after: Nat, +lines: Nat,
  height: {Nat.is_le(before, Nat.add(after, lines)) == True{} : Bool},
  target: {Nat.is_le(after, 1n) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(before, 1n), lines) == True{} : Bool}:
  predecessor(before, lines, A.le_trans(before, Nat.add(after, lines), 1n+lines,
    height, Bounds.add_right(after, 1n, lines, target)))

def cells_pay(+before: G.Board, +after: G.Board, +lines: Nat, +h: Nat,
  enough_lines: {Nat.is_le(Nat.sub(h, 1n), lines) == True{} : Bool},
  balance: {Nat.add(C.total(after), Nat.mul(lines, 10n)) == Nat.add(C.total(before), 4n) : Nat}) ->
  {D.cell_budget(C.total(before), h) == False{} : Bool}:
  %balance : {Nat.is_lt(_, Nat.mul(Nat.sub(h, 1n), 10n)) == False{} : Bool}
  no_strict(Nat.mul(Nat.sub(h, 1n), 10n), Nat.add(C.total(after), Nat.mul(lines, 10n)),
    A.le_trans(Nat.mul(Nat.sub(h, 1n), 10n), Nat.mul(lines, 10n), Nat.add(C.total(after), Nat.mul(lines, 10n)),
      times_ten(Nat.sub(h, 1n), lines, enough_lines),
      Bounds.add_both(0n, C.total(after), Nat.mul(lines, 10n), Nat.mul(lines, 10n),
        A.zero_le(C.total(after)), A.le_refl(Nat.mul(lines, 10n)))))

def play_balance(+before: G.Board, +outcome: G.Outcome, +next: G.State, +lines: Nat,
  accepted: {outcome == G.Played{next, lines} : G.Outcome},
  balance: State.PlayBalance(before, outcome)) ->
  {Nat.add(C.total(State.state_board(next)), Nat.mul(lines, 10n)) == Nat.add(C.total(before), 4n) : Nat}:
  match next:
    case G.State{board, bag}:
      %accepted : State.PlayBalance(before, _)
      balance

def packed_sound(+turn: G.Turn, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  valid: State.BoardValid(State.turn_board(turn)),
  packed: {O.packed(State.turn_board(turn)) == True{} : Bool},
  +played: {G.play(turn, rotation, column) == G.Played{next, lines} : G.Outcome},
  low: {S.low_boundary(next) == True{} : Bool}) ->
  {D.cell_budget(C.total(State.turn_board(turn)), G.height(O.rows(State.turn_board(turn)))) == False{} : Bool}:
  match turn:
    case G.Turn{+board, +bag, +piece}:
      %Equal.sym(Nat, G.height(O.rows(board)), R.board_height(board), Height.exact(board)) :
        {D.cell_budget(C.total(board), _) == False{} : Bool}
      +terminal = target_height(next, low)
      bounds = Height.successful(board, bag, piece, rotation, column, next, lines, packed, played)
      +a = R.board_height(board)
      +b = R.board_height(State.state_board(next))
      cells_pay(board, State.state_board(next), lines, a,
        clear_minimum(a, b, lines,
          Pair.fst({Nat.is_le(a, Nat.add(b, lines)) == True{} : Bool},
            {Nat.is_le(Nat.add(b, lines), Nat.add(a, 4n)) == True{} : Bool}, bounds), terminal),
        play_balance(board, G.play(G.Turn{board, bag, piece}, rotation, column), next, lines, played,
          Conservation.play(G.Turn{board, bag, piece}, rotation, column, valid)))

def fixed_count(+board: G.Board) -> {D.board_cells(board) == D.cells(C.columns(board)) : Nat}:
  match board:
    case G.Board{a,b,c,d,e,f,g,h,i,j}: {==}

def height_checked(+flag: Bool, +turn: G.Turn, rotation: G.Rotation, column: Nat, +next: G.State, +lines: Nat,
  observed: {flag == Nat.is_le(G.height(O.rows(State.turn_board(turn))), 6n) : Bool},
  valid: State.BoardValid(State.turn_board(turn)),
  packed: {O.packed(State.turn_board(turn)) == True{} : Bool},
  played: {G.play(turn, rotation, column) == G.Played{next, lines} : G.Outcome},
  low: {S.low_boundary(next) == True{} : Bool}) ->
  {D.on_height(flag, State.turn_board(turn), G.height(O.rows(State.turn_board(turn)))) == False{} : Bool}:
  match flag:
    case False{}: {==}
    case True{}:
      +board = State.turn_board(turn)
      +h = G.height(O.rows(board))
      height = A.le_left(h, R.board_height(board), 6n, Height.exact(board),
        Equal.sym(Bool, True{}, Nat.is_le(h, 6n), observed))
      %Equal.sym(Nat, D.board_cells(board), C.total(board),
        Equal.trans(Nat, D.board_cells(board), D.cells(C.columns(board)), C.total(board),
          fixed_count(board), Count.exact(board, height))) :
        {D.cell_budget(_, h) == False{} : Bool}
      packed_sound(turn, rotation, column, next, lines, valid, packed, played, low)

def packed_checked(+flag: Bool, +turn: G.Turn, rotation: G.Rotation, column: Nat, +next: G.State, +lines: Nat,
  observed: {flag == SolidSpec.column(O.rows(State.turn_board(turn))) : Bool},
  valid: State.BoardValid(State.turn_board(turn)),
  played: {G.play(turn, rotation, column) == G.Played{next, lines} : G.Outcome},
  low: {S.low_boundary(next) == True{} : Bool}) ->
  {D.on_packed(flag, State.turn_board(turn), G.height(O.rows(State.turn_board(turn)))) == False{} : Bool}:
  match flag:
    case False{}: {==}
    case True{}:
      +rows = O.rows(State.turn_board(turn))
      height_checked(Nat.is_le(G.height(rows), 6n), turn, rotation, column, next, lines, {==}, valid,
        Equal.trans(Bool, SolidSpec.column_prefix(rows), SolidSpec.column(rows), True{},
          Equal.sym(Bool, SolidSpec.column(rows), SolidSpec.column_prefix(rows), Solid.column(rows)),
          Equal.sym(Bool, True{}, SolidSpec.column(rows), observed)), played, low)

def validity(+board: G.Board, +checked: {D.valid(board) == True{} : Bool}) -> State.BoardValid(board):
  +clean = U32.is_zero(G.full_rows(board))
  +live = Bool.not(G.is_lost(board))
  (FullClear.zero_true(G.full_rows(board), E.and_left(clean, live, checked)),
    PolicyProof.not_true(G.is_lost(board), E.and_right(clean, live, checked)))

def validity_checked(+flag: Bool, +turn: G.Turn, rotation: G.Rotation, column: Nat, +next: G.State, +lines: Nat,
  observed: {flag == D.valid(State.turn_board(turn)) : Bool},
  played: {G.play(turn, rotation, column) == G.Played{next, lines} : G.Outcome},
  low: {S.low_boundary(next) == True{} : Bool}) ->
  {D.on_valid(flag, State.turn_board(turn), O.rows(State.turn_board(turn))) == False{} : Bool}:
  match flag:
    case False{}: {==}
    case True{}: packed_checked(SolidSpec.column(O.rows(State.turn_board(turn))), turn, rotation, column, next, lines,
      {==}, validity(State.turn_board(turn), Equal.sym(Bool, True{}, D.valid(State.turn_board(turn)), observed)),
      played, low)

def sound(+turn: G.Turn, rotation: G.Rotation, column: Nat, +next: G.State, +lines: Nat,
  played: {G.play(turn, rotation, column) == G.Played{next, lines} : G.Outcome},
  low: {S.low_boundary(next) == True{} : Bool}) ->
  {D.impossible(State.turn_board(turn)) == False{} : Bool}:
  validity_checked(D.valid(State.turn_board(turn)), turn, rotation, column, next, lines, {==}, played, low)
