import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/Solid.bend as Solid
import ./CodecRoofGridLaws.bend as Grid

# 349. Physical observations of the native row masks

def after(skip: Nat,n: Nat,word: Word(n)) -> Bool:
  match skip:
    case 0n: Solid.zero_bits(n,word)
    case 1n+r:
      match n word:
        case 0n WNil{}: True{}
        case 1n+k WCon{_,tail}: after(r,k,tail)

def zero_after(n: Nat,word: Word(n),skip: Nat) -> Bool:
  after(skip,n,word)

def observed(+n: Nat,+row: Nat,ones: Word(n),zeros: Word(n),common: Word(n),+occupied: Word(n)) -> Free.Row:
  Free.Row{Bool.not(Cells.bit(n,ones,row)),Bool.not(Cells.bit(n,zeros,row)),
    Cells.bit(n,common,row),Cells.bit(n,occupied,row),Bool.not(zero_after(n,occupied,1n+row))}

# Guarantees: the executable row-mask decoder reads exactly the four indexed bits and the occupancy strictly above the row.
# Why it matters: the fixed-bit and row gates can reason directly about physical cells in a typed rectangle.
law codec_row_sweep_row_masks_physical:
  for +height: Nat
  for +row: Nat
  for +ones: Word(height)
  for +zeros: Word(height)
  for +common: Word(height)
  for +occupied: Word(height)
  for +fits: {Nat.is_le(height,32n) == True{} : Bool}
  for +inside: {Nat.is_lt(row,32n) == True{} : Bool}
  {Free.row_masks(row,U32{Grid.fit(32n,height,ones)},U32{Grid.fit(32n,height,zeros)},
     U32{Grid.fit(32n,height,common)},U32{Grid.fit(32n,height,occupied)}) ==
    observed(height,row,ones,zeros,common,occupied) : Free.Row}
