import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBandRowsLaws.bend as Rows
import ./CodecRoofBandsLaws.bend as Bands
import ./CodecRoofBinGateLaws.bend as Native
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasksLaws.bend as Masks

# 245. Canonical catalog rows from the exact physical band gates

def lower_ok(+rows: Nat,+width: Nat,board: Grid.Grid(width,Nat.add(rows,8n))) -> Bool:
  Rows.proper_rows(rows,width,Grid.transpose(width,rows,Bands.lower_columns(width,rows,8n,board)))

def upper_ok(+rows: Nat,+width: Nat,board: Grid.Grid(width,Nat.add(rows,8n))) -> Bool:
  Native.rows(Upper.shifted_layout(rows,Grid.native_columns(width,Nat.add(rows,8n),board)))

# Guarantees: with an occupied ceiling, the catalog accepts exactly when both physical band row gates and its whole-board budget pass.
# Why it matters: the native gate for upper rows, the lower inspector and the canonical catalog classify the same structural boards.
law codec_roof_catalog_structure_from_bands:
  for +rows: Nat
  for +others: Nat
  for +cap: Nat
  for +board: Grid.Grid(1n+others,Nat.add(rows,8n))
  for +inside: {Nat.is_le(Nat.add(rows,8n),32n) == True{} : Bool}
  for occupied: {Rows.last(Nat.add(rows,8n),Masks.mask(False{},1n+others,Nat.add(rows,8n),board)) == True{} : Bool}
  {Catalog.accepts_stats(1n+others,cap,Catalog.measure(Grid.native_columns(1n+others,Nat.add(rows,8n),board))) ==
    Bool.and(Bool.and(lower_ok(rows,1n+others,board),upper_ok(rows,1n+others,board)),
      Rows.budget(1n+others,cap,Catalog.measure(Grid.native_columns(1n+others,Nat.add(rows,8n),board)))) : Bool}
