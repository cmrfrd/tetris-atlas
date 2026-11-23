import Base
import ../Tetris/Game.bend as G
import ./Cells.bend as C
import ./Solid.bend as S

# One bit per physical row that contains at least one cell, including overflow.
def rows(board: G.Board) -> U32:
  G.Board{a,b,c,d,e,f,g,h,i,j} = board
  U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(a,b),c),d),e),f),g),h),i),j)

# Independent cell observation; unlike full_at, one column is sufficient.
def at(board: G.Board, +row: Nat) -> Bool:
  G.Board{a,b,c,d,e,f,g,h,i,j} = board
  Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(
    C.cell(a,row),C.cell(b,row)),C.cell(c,row)),C.cell(d,row)),C.cell(e,row)),
    C.cell(f,row)),C.cell(g,row)),C.cell(h,row)),C.cell(i,row)),C.cell(j,row))

# No globally empty row below the highest cell. Individual columns may have holes.
def packed(board: G.Board) -> Bool:
  S.column_prefix(rows(board))

def result(cleared: G.Board & Nat) -> G.Board:
  (board,count) = cleared
  board
