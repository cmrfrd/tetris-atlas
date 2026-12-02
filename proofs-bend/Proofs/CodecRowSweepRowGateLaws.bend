import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecPrefix.bend as Prefix
import ../Tetris/Solid.bend as Solid
import ./CodecRoofBandRowsLaws.bend as Band
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasksLaws.bend as Masks

# 348. Catalog row admission with an arbitrary ceiling

def scan(+height: Nat,+width: Nat,rows: Grid.Grid(height,width)) -> Bool:
  match height rows:
    case 0n Unit{}: True{}
    case 1n+k Grid.Line{head,+rest}:
      Bool.and(Free.allows_row(width,Cells.count(width,head),True{},False{},
        Bool.not(Solid.zero_bits(k,Masks.rows_mask(False{},k,width,rest)))),
        scan(k,width,rest))

# Guarantees: the native row rule on an entire physical row rejects exactly full rows and empty rows below an occupied row.
# Why it matters: this is the local test the partial-row replay must reconstruct from the completed columns and the live suffix.
law codec_row_sweep_entire_row_gate:
  for +width: Nat
  for +row: Word(width)
  for +above: Bool
  {Free.allows_row(width,Cells.count(width,row),True{},False{},above) ==
    Bool.and(Bool.not(Masks.reduce(True{},width,row)),
      Bool.or(Masks.reduce(False{},width,row),Bool.not(above))) : Bool}

# Guarantees: the native test using completed-column flags and the pending row population equals the test on the joined physical row.
# Why it matters: the split used by the row sweep preserves full-row and current-row occupancy decisions.
law codec_row_sweep_split_row_gate:
  for +done: Nat
  for +pending: Nat
  for +closed: Word(done)
  for +open: Word(pending)
  for +above: Bool
  -full = Prefix.join(done,pending,closed,open)
  {Free.allows_row(pending,Cells.count(pending,open),
     Masks.reduce(True{},done,closed),Masks.reduce(False{},done,closed),above) ==
    Free.allows_row(Nat.add(done,pending),Cells.count(Nat.add(done,pending),full),True{},False{},above) : Bool}

# Guarantees: catalog row geometry agrees with applying the native row rule at every physical row, including any number of empty rows at the top.
# Why it matters: the reference test accepts all valid heights, including an entirely empty board.
law codec_row_sweep_catalog_row_gate:
  for +others: Nat
  for +height: Nat
  for +rows: Grid.Grid(height,1n+others)
  for +inside: {Nat.is_le(height,32n) == True{} : Bool}
  {Band.catalog(Catalog.measure(Grid.native_columns(1n+others,height,Grid.transpose(height,1n+others,rows)))) ==
    scan(height,1n+others,rows) : Bool}
