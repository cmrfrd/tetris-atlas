# Final-piece cutoff. A packed board of height h needs at least h - 1 clears
# to reach height one. If exactly h - 1 rows clear, at least one cell must
# survive. A budget that only pays for those rows is insufficient.
import Base
import ./Game.bend as G
import ./Occupancy.bend as O
import ./Solid.bend as Solid

def cells(columns: +List<U32>) -> Nat:
  match columns:
    case Nil{}: 0n
    case Con{column, rest}: Nat.add(U32.popcount(column), cells(rest))

# The runtime board has exactly ten columns. Count directly from its fields.
def board_cells(board: G.Board) -> Nat:
  G.Board{a,b,c,d,e,f,g,h,i,j} = board
  Nat.add(U32.popcount(a), Nat.add(U32.popcount(b), Nat.add(U32.popcount(c),
    Nat.add(U32.popcount(d), Nat.add(U32.popcount(e), Nat.add(U32.popcount(f),
      Nat.add(U32.popcount(g), Nat.add(U32.popcount(h), Nat.add(U32.popcount(i),
        Nat.add(U32.popcount(j), 0n))))))))))

def cell_budget(count: Nat, height: Nat) -> Bool:
  Nat.is_le(Nat.add(count, 4n), Nat.mul(Nat.sub(height, 1n), 10n))

def on_height(in_band: Bool, board: G.Board, height: Nat) -> Bool:
  match in_band:
    case False{}: False{}
    case True{}: cell_budget(board_cells(board), height)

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
