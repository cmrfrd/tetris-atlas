import Base
import ../Tetris/Game.bend as G
import ./Cells.bend as C

def Complete(+original: G.Board, +mask: U32, +offset: Nat, cleared: G.Board & Nat) -> Type:
  (board, count) = cleared
  {G.full_rows(board) == 0 : U32} &
  {board == C.filter_board(original, mask) : G.Board} &
  {count == Nat.add(offset, C.column_count(mask)) : Nat} &
  {Nat.add(C.total(board), Nat.mul(C.column_count(mask), 10n)) == C.total(original) : Nat}
