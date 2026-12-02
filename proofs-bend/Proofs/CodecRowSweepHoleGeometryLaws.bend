import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRowSweepLabelsLaws.bend as Labels

# 357. Physical hole counts in row order

def holes(height: Nat,+width: Nat,rows: Grid.Grid(height,width)) -> Nat:
  match height rows:
    case 0n Unit{}: 0n
    case 1n++k Grid.Line{head,+above}:
      Nat.add(holes(k,width,above),Labels.dropped(width,Grid.row_union(width,Grid.row_words(k,width,above)),head))

# Guarantees: adding row debits in sweep order counts exactly the catalog's column holes, including all empty edges and interior gaps.
# Why it matters: the replay budget can be compared with the independently measured restored rectangle.
law codec_row_sweep_geometry_holes:
  for +height: Nat
  for +width: Nat
  for +rows: Grid.Grid(height,width)
  for fits: {Nat.is_le(height,32n) == True{} : Bool}
  {holes(height,width,rows) ==
    Bound.charged(Catalog.measure(Grid.native_columns(width,height,Grid.transpose(height,width,rows)))) : Nat}
