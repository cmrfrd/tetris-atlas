# Proof-facing observations and postconditions, outside the runtime core.
import Base
import ../Tetris/Game.bend as G
import ./Cells.bend as Cells

def lines(cleared: G.Board & Nat) -> Nat:
  (board, count) = cleared
  count

def LinesBound(outcome: G.Outcome) -> Type:
  match outcome:
    case G.Invalid{}: Unit
    case G.TopOut{}: Unit
    case G.Played{state, count}: {Nat.is_le(count, 4n) == True{} : Bool}

def DrawEffect(-original: G.Board, +piece: G.Piece, result: Maybe<&2, G.Turn>) -> Type:
  match result:
    case None{}: Unit
    case Some{G.Turn{board, remaining, current}}:
      {board == original : G.Board} & {current == piece : G.Piece} &
      {U32.and(remaining, G.piece_mask(piece)) == 0 : U32}

def OtherPiece(-effective: U32, piece: G.Piece, result: Maybe<&2, G.Turn>) -> Type:
  match result:
    case None{}: Unit
    case Some{G.Turn{board, remaining, current}}:
      {U32.and(remaining, G.piece_mask(piece)) == U32.and(effective, G.piece_mask(piece)) : U32}

def draw_flags(board: G.Board, +mask: U32, +piece: G.Piece, zero: Bool) -> Maybe<&2, G.Turn>:
  +bag = G.refill(mask, zero)
  G.draw_if(board, bag, piece, G.available(bag, piece))

def board_cells(board: G.Board) -> Nat:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  Nat.add(Nat.add(Nat.add(U32.popcount(a), U32.popcount(b)), Nat.add(U32.popcount(c), U32.popcount(d))),
    Nat.add(Nat.add(Nat.add(U32.popcount(e), U32.popcount(f)), Nat.add(U32.popcount(g), U32.popcount(h))),
            Nat.add(U32.popcount(i), U32.popcount(j))))

def state_cells(state: G.State) -> Nat:
  G.State{board, remaining} = state
  board_cells(board)

def state_bag_count(state: G.State) -> Nat:
  G.State{board, remaining} = state
  U32.popcount(remaining)

def play_draw(result: Maybe<&2, G.Turn>, rotation: G.Rotation, column: Nat) -> G.Outcome:
  match result:
    case None{}: G.Invalid{}
    case Some{turn}: G.play(turn, rotation, column)

# Physical ceiling observation: bits 20..31 of any column are above play.
def above(column: U32) -> Bool:
  U32.is_ne(U32.shrn(column, 20n), 0)

def or_fold(columns: +List<U32>, acc: U32) -> U32:
  match columns:
    case Nil{}: acc
    case Con{head, tail}: or_fold(tail, U32.or(acc, head))

def above_fold(columns: +List<U32>, acc: Bool) -> Bool:
  match columns:
    case Nil{}: acc
    case Con{head, tail}: above_fold(tail, Bool.or(acc, above(head)))

def overflow(board: G.Board) -> Bool:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  above_fold([b, c, d, e, f, g, h, i, j], above(a))

# Pipeline model: merge and clear are shared spatial primitives, still awaiting
# their full cell-level correctness proofs. Classification observes the CLEARED board.
def classify(board: G.Board, remaining: U32, count: Nat, lost: Bool) -> G.Outcome:
  match lost:
    case True{}: G.TopOut{}
    case False{}: G.Played{G.State{board, remaining}, count}

def after_clear(remaining: U32, cleared: G.Board & Nat) -> G.Outcome:
  (+board, count) = cleared
  classify(board, remaining, count, overflow(board))

def after_placement(board: G.Board, remaining: U32, shape: G.Shape, column: Nat, valid: Bool) -> G.Outcome:
  match valid:
    case False{}: G.Invalid{}
    case True{}:
      +placed = G.merge(board, shape, column)
      +mask = G.full_rows(placed)
      after_clear(remaining, G.clear(4n, mask, placed, 0n, U32.is_zero(mask)))

def expected_shape(board: G.Board, remaining: U32, shape: G.Shape, +column: Nat) -> G.Outcome:
  G.Shape{a, b, c, d, +width} = shape
  after_placement(board, remaining, G.Shape{a, b, c, d, width}, column,
    Nat.is_le(column, Nat.sub(10n, width)))

def expected_play(turn: G.Turn, rotation: G.Rotation, column: Nat) -> G.Outcome:
  G.Turn{board, remaining, current} = turn
  expected_shape(board, remaining, G.shape(current, rotation), column)

# Successful-state board contract; terminal/rejected outcomes carry no successor.
def BoardValid(+board: G.Board) -> Type:
  {G.full_rows(board) == 0 : U32} & {G.is_lost(board) == False{} : Bool}

def BoardPreserved(outcome: G.Outcome) -> Type:
  match outcome:
    case G.Invalid{}: Unit
    case G.TopOut{}: Unit
    case G.Played{G.State{board, remaining}, lines}: BoardValid(board)

def turn_board(turn: G.Turn) -> G.Board:
  G.Turn{board, remaining, current} = turn
  board

# A bag is exactly a subset of the seven standard pieces, possibly exhausted.
def BagValid(mask: U32) -> Type:
  {U32.shrn(mask, 7n) == 0 : U32}

def DrawBagValid(result: Maybe<&2, G.Turn>) -> Type:
  match result:
    case None{}: Unit
    case Some{G.Turn{board, remaining, current}}: BagValid(remaining)

def PlayBagValid(outcome: G.Outcome) -> Type:
  match outcome:
    case G.Invalid{}: Unit
    case G.TopOut{}: Unit
    case G.Played{G.State{board, remaining}, count}: BagValid(remaining)

def state_bag(state: G.State) -> U32:
  G.State{board, remaining} = state
  remaining

def turn_bag(turn: G.Turn) -> U32:
  G.Turn{board, remaining, current} = turn
  remaining

def DrawCount(+effective: U32, result: Maybe<&2, G.Turn>) -> Type:
  match result:
    case None{}: Unit
    case Some{G.Turn{board, remaining, current}}:
      {1n+Cells.column_count(remaining) == Cells.column_count(effective) : Nat}

def PlayBalance(+before: G.Board, outcome: G.Outcome) -> Type:
  match outcome:
    case G.Invalid{}: Unit
    case G.TopOut{}: Unit
    case G.Played{G.State{board, remaining}, lines}:
      {Nat.add(Cells.total(board), Nat.mul(lines, 10n)) == Nat.add(Cells.total(before), 4n) : Nat}

def state_board(state: G.State) -> G.Board:
  G.State{board, remaining} = state
  board

def StateValid(+state: G.State) -> Type:
  G.State{board, remaining} = state
  BoardValid(board) & BagValid(remaining)

def PlayMask(+before: U32, outcome: G.Outcome) -> Type:
  match outcome:
    case G.Invalid{}: Unit
    case G.TopOut{}: Unit
    case G.Played{G.State{board, remaining}, lines}: {remaining == before : U32}
