import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecPrefix.bend as Prefix
import ../Tetris/Solid.bend as Solid
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasksLaws.bend as Masks
import ./CodecRowSweepRowMasksLaws.bend as Decoder

# 352. Occupancy of a split row rectangle

def join_rows(height: Nat,+left: Nat,+right: Nat,a: Grid.Grid(height,left),b: Grid.Grid(height,right)) ->
  Grid.Grid(height,Nat.add(left,right)):
  match height a b:
    case 0n Unit{} Unit{}: Unit{}
    case 1n+k Grid.Line{head,tail} Grid.Line{other,rest}:
      Grid.Line{Prefix.join(left,right,head,other),join_rows(k,left,right,tail,rest)}

def occupied(+height: Nat,+width: Nat,rows: Grid.Grid(height,width)) -> Bool:
  Bool.not(Solid.zero_bits(height,Masks.rows_mask(False{},height,width,rows)))

def stack(low: Nat,+high: Nat,+width: Nat,bottom: Grid.Grid(low,width),top: Grid.Grid(high,width)) ->
  Grid.Grid(Nat.add(low,high),width):
  match low bottom:
    case 0n Unit{}: top
    case 1n+k Grid.Line{row,rest}: Grid.Line{row,stack(k,high,width,rest,top)}

# Guarantees: reading a physical row mask at the join above the lower rows gives the reduction of the row at that join.
# Why it matters: the completed-column row flags and the current closed row are views of the same cells.
law codec_row_sweep_mask_at_row:
  for +all: Bool
  for +below: Nat
  for +higher: Nat
  for +width: Nat
  for +bottom: Grid.Grid(below,width)
  for +row: Word(width)
  for +above: Grid.Grid(higher,width)
  -height = Nat.add(below,1n+higher)
  -board = stack(below,1n+higher,width,bottom,Grid.Line{row,above})
  {Cells.bit(height,Masks.rows_mask(all,height,width,board),below) == Masks.reduce(all,width,row) : Bool}

# Guarantees: the packed mask strictly above the joined row is occupied exactly when the physical higher rectangle is occupied.
# Why it matters: the row above flag omits the current row and all rows below it.
law codec_row_sweep_mask_above_row:
  for +below: Nat
  for +higher: Nat
  for +width: Nat
  for +bottom: Grid.Grid(below,width)
  for +row: Word(width)
  for +above: Grid.Grid(higher,width)
  -height = Nat.add(below,1n+higher)
  -board = stack(below,1n+higher,width,bottom,Grid.Line{row,above})
  {Bool.not(Decoder.zero_after(height,Masks.rows_mask(False{},height,width,board),1n+below)) ==
    occupied(higher,width,above) : Bool}

# Guarantees: a joined rectangle has an occupied cell exactly when either of its two column groups has an occupied cell.
# Why it matters: above-row occupancy can be computed separately on the completed columns and on the pending rectangle.
law codec_row_sweep_split_occupancy:
  for +height: Nat
  for +left: Nat
  for +right: Nat
  for +done: Grid.Grid(height,left)
  for +pending: Grid.Grid(height,right)
  {occupied(height,Nat.add(left,right),join_rows(height,left,right,done,pending)) ==
    Bool.or(occupied(height,left,done),occupied(height,right,pending)) : Bool}

# Guarantees: the union of the replayed row words has an occupied column exactly when the supplied physical rectangle has an occupied cell.
# Why it matters: the same pending occupancy appears in the sweep state and in the full-board row geometry.
law codec_row_sweep_union_occupancy:
  for +height: Nat
  for +width: Nat
  for +rows: Grid.Grid(height,width)
  {Masks.reduce(False{},width,Grid.row_union(width,Grid.row_words(height,width,rows))) ==
    occupied(height,width,rows) : Bool}
