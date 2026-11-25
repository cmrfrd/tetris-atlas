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
import ./Capacity.bend as Capacity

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

def zero_parts(+a: Nat, +b: Nat, empty: {Nat.add(a, b) == 0n : Nat}) ->
  {a == 0n : Nat} & {b == 0n : Nat}:
  match a:
    case 0n: ({==}, empty)
    case 1n+more:
      Empty.absurd({1n+more == 0n : Nat} & {b == 0n : Nat},
        A.false_true(Equal.cong(Nat, Bool, n => Nat.is_le(n, 0n), 1n+Nat.add(more, b), 0n, empty)))

def zeros(+n: Nat, columns: +List<Word(n)>) -> +List<Word(n)>:
  match columns:
    case Nil{}: []
    case Con{head, rest}: Con{Word.zero(n), zeros(n, rest)}

def empty_cons(+n: Nat, +head: Word(n), +rest: +List<Word(n)>,
  parts: {C.count(n, head) == 0n : Nat} & {Capacity.total(n, rest) == 0n : Nat},
  descend: {Capacity.total(n, rest) == 0n : Nat} -> {rest == zeros(n, rest) : +List<Word(n)>}) ->
  {Con{head, rest} == Con{Word.zero(n), zeros(n, rest)} : +List<Word(n)>}:
  (here, later) = parts
  %FullClear.count_zero_word(n, head, here) : {Con{head, rest} == Con{_, zeros(n, rest)} : +List<Word(n)>}
  %descend(later) : {Con{head, rest} == Con{head, _} : +List<Word(n)>}
  {==}

def empty_columns(+n: Nat, +columns: +List<Word(n)>, empty: {Capacity.total(n, columns) == 0n : Nat}) ->
  {columns == zeros(n, columns) : +List<Word(n)>}:
  match columns:
    case Nil{}: {==}
    case Con{+head, +rest}:
      empty_cons(n, head, rest, zero_parts(C.count(n, head), Capacity.total(n, rest), empty),
        remaining => empty_columns(n, rest, remaining))

def from_words(columns: +List<Word(32n)>) -> G.Board:
  match columns:
    case [a,b,c,d,e,f,g,h,i,j]: G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},U32{h},U32{i},U32{j}}
    case _: G.empty()

def empty_board(+board: G.Board, empty: {C.total(board) == 0n : Nat}) -> {board == G.empty() : G.Board}:
  match board:
    case G.Board{U32{+a},U32{+b},U32{+c},U32{+d},U32{+e},U32{+f},U32{+g},U32{+h},U32{+i},U32{+j}}:
      +cols : +List<Word(32n)> = [a,b,c,d,e,f,g,h,i,j]
      Equal.cong(+List<Word(32n)>, G.Board, words => from_words(words), cols, zeros(32n, cols), empty_columns(32n, cols, empty))

def height_paid(+cells: Nat, +board: G.Board, count: {cells == C.total(board) : Nat},
  low: {Nat.is_le(R.board_height(board), 1n) == True{} : Bool}) ->
  {Nat.is_le(R.board_height(board), cells) == True{} : Bool}:
  match cells:
    case 0n:
      %Equal.sym(G.Board, board, G.empty(), empty_board(board, Equal.sym(Nat, 0n, C.total(board), count))) :
        {Nat.is_le(R.board_height(_), 0n) == True{} : Bool}
      {==}
    case 1n+more:
      A.le_trans(R.board_height(board), 1n, 1n+more, low, A.zero_le(more))

def no_le(+lower: Nat, +upper: Nat, bound: {Nat.is_le(1n+lower, upper) == True{} : Bool}) ->
  {Nat.is_le(upper, lower) == False{} : Bool}:
  match lower upper:
    case _ 0n: Empty.absurd({Nat.is_le(0n, lower) == False{} : Bool}, A.false_true(bound))
    case 0n 1n+more: {==}
    case 1n+lo 1n+hi: no_le(lo, hi, bound)

def paid_lines(+h: Nat, +end: Nat, +cells: Nat, +lines: Nat,
  after: {Nat.is_le(1n+h, Nat.add(end, lines)) == True{} : Bool},
  low: {Nat.is_le(end, 1n) == True{} : Bool},
  filled: {Nat.is_le(end, cells) == True{} : Bool}) ->
  {Nat.is_le(1n+Nat.mul(h, 10n), Nat.add(cells, Nat.mul(lines, 10n))) == True{} : Bool}:
  match end:
    case 0n:
      +lo = Nat.mul(h, 10n)
      +paid = Nat.mul(lines, 10n)
      A.le_trans(1n+lo, Nat.add(10n, lo), Nat.add(cells, paid), Bounds.add_right(0n, 9n, lo, A.zero_le(9n)),
        A.le_trans(Nat.add(10n, lo), paid, Nat.add(cells, paid),
          times_ten(1n+h, lines, after), Bounds.add_right(0n, cells, paid, A.zero_le(cells))))
    case 1n:
      Bounds.add_both(1n, cells, Nat.mul(h, 10n), Nat.mul(lines, 10n), filled,
        times_ten(h, lines, after))
    case 2n+unused:
      Empty.absurd({Nat.is_le(1n+Nat.mul(h, 10n), Nat.add(cells, Nat.mul(lines, 10n))) == True{} : Bool},
        A.false_true(low))

def sub_zero(+n: Nat) -> {Nat.sub(n, 0n) == n : Nat}:
  match n:
    case 0n: {==}
    case 1n+more: {==}

def cells_pay(+before: G.Board, +after: G.Board, +lines: Nat, +h: Nat,
  enough_lines: {Nat.is_le(h, Nat.add(R.board_height(after), lines)) == True{} : Bool},
  +low: {Nat.is_le(R.board_height(after), 1n) == True{} : Bool},
  balance: {Nat.add(C.total(after), Nat.mul(lines, 10n)) == Nat.add(C.total(before), 4n) : Nat}) ->
  {D.cell_budget(C.total(before), h) == False{} : Bool}:
  match h:
    case 0n:
      %Equal.sym(Nat, Nat.add(C.total(before), 4n), 1n+Nat.add(C.total(before), 3n), A.add_succ(C.total(before), 3n)) :
        {Nat.is_le(_, 0n) == False{} : Bool}
      {==}
    case 1n+ +more:
      %Equal.sym(Nat, Nat.sub(more, 0n), more, sub_zero(more)) :
        {Nat.is_le(Nat.add(C.total(before), 4n), Nat.mul(_, 10n)) == False{} : Bool}
      %balance : {Nat.is_le(_, Nat.mul(more, 10n)) == False{} : Bool}
      no_le(Nat.mul(more, 10n), Nat.add(C.total(after), Nat.mul(lines, 10n)),
        paid_lines(more, R.board_height(after), C.total(after), lines, enough_lines, low,
          height_paid(C.total(after), after, {==}, low)))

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
        Pair.fst({Nat.is_le(a, Nat.add(b, lines)) == True{} : Bool},
          {Nat.is_le(Nat.add(b, lines), Nat.add(a, 4n)) == True{} : Bool}, bounds), terminal,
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
