# Final-piece cutoff. A packed board of height h needs at least h - 1 clears
# to reach height one. Give every existing cell and all four new cells to
# those clears, even if some of them would have to survive.
import Base
import ./Game.bend as G
import ./Cells.bend as C
import ./Occupancy.bend as O
import ./Solid.bend as Solid

def cells(columns: +List<U32>) -> Nat:
  match columns:
    case Nil{}: 0n
    case Con{column, rest}: Nat.add(U32.popcount(column), cells(rest))

def cell_budget(count: Nat, height: Nat) -> Bool:
  Nat.is_lt(Nat.add(count, 4n), Nat.mul(Nat.sub(height, 1n), 10n))

def on_height(in_band: Bool, board: G.Board, height: Nat) -> Bool:
  match in_band:
    case False{}: False{}
    case True{}: cell_budget(cells(C.columns(board)), height)

def on_packed(packed: Bool, board: G.Board, +height: Nat) -> Bool:
  match packed:
    case False{}: False{}
    case True{}: on_height(Nat.is_le(height, 6n), board, height)

def on_valid(valid: Bool, board: G.Board, +rows: U32) -> Bool:
  match valid:
    case False{}: False{}
    case True{}: on_packed(Solid.column(rows), board, G.height(rows))

def valid(+board: G.Board) -> Bool:
  Bool.and(U32.is_zero(G.full_rows(board)), Bool.not(G.is_lost(board)))

def impossible(+board: G.Board) -> Bool:
  on_valid(valid(board), board, O.rows(board))
