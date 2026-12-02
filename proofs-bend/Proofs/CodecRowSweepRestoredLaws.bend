import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecPrefix.bend as Prefix
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecRowSweepResidueLaws.bend as Residue

# 346. Cell counts after restoring the partial column

def word(+seen: Nat,+open: Nat,+suffix: Nat,upper: Word(seen),lower: Word(open),
  rest: Word(Nat.mul(suffix,Nat.add(seen,open)))) -> Word(Nat.mul(1n+suffix,Nat.add(seen,open))):
  +rows = Nat.add(seen,open)
  Prefix.join(rows,Nat.mul(suffix,rows),Prefix.join(seen,open,upper,lower),rest)

def unread(+open: Nat,+suffix_cells: Nat,lower: Word(open),rest: Word(suffix_cells)) -> Nat:
  Nat.add(Cells.count(open,lower),Cells.count(suffix_cells,rest))

# Guarantees: counting a catalog word equals counting its occupied bits at every supported row height.
# Why it matters: cell counts of any fixed prefix and its variable continuation can be added in word order.
law codec_row_sweep_catalog_word_population:
  for +rows: Nat
  for +width: Nat
  for +packed: Word(Nat.mul(width,rows))
  for bounded: {Nat.is_le(rows,32n) == True{} : Bool}
  {Residue.catalog_cells(rows,width,packed) == Cells.count(Nat.mul(width,rows),packed) : Nat}

# Guarantees: restoring the prefix adds exactly the occupied-cell count of the scanner's packed partial column.
# Why it matters: the previously conditional residue correction can use the actual cell split for every stitched suffix.
law codec_row_sweep_restored_cell_split:
  for +seen: Nat
  for +open: Nat
  for +suffix: Nat
  for +upper: Word(seen)
  for +lower: Word(open)
  for +rest: Word(Nat.mul(suffix,Nat.add(seen,open)))
  for +bounded: {Nat.is_le(Nat.add(seen,open),32n) == True{} : Bool}
  {Residue.catalog_cells(Nat.add(seen,open),1n+suffix,word(seen,open,suffix,upper,lower,rest)) ==
    Nat.add(Cells.column_count(Charge.pack_prefix(seen,0,upper)),unread(open,Nat.mul(suffix,Nat.add(seen,open)),lower,rest)) : Nat}
