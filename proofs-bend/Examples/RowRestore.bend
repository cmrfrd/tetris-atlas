import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/RowRestore.bend as R

def raw() -> G.Board:
  G.Board{2147483649,2147483650,2147483652,2147483656,2147483664,
    2147483680,2147483712,2147483776,2147483904,2147484160}

# Guarantees: these raw boundary examples include row 31, all rows, no removed rows and nonadjacent removed rows.
# Why it matters: bit order, high padding and ten-column order must match the restoration interface.
law row_restore_boundaries:
  {([C.filter_column(2147483649,2147483648),R.column(1,2147483648),
     C.filter_column(4294967295,4294967295),R.column(0,4294967295),
     C.filter_column(26,18),R.column(4,18),R.column(2147483649,0)],
    R.board(C.filter_board(raw(),2147483648),2147483648)) ==
   ([1,2147483649,0,4294967295,4,26,2147483649],raw()) : +List<U32> & G.Board}

def row_restore_boundaries():
  {==}
