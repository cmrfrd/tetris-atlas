import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ./CodecRoofBandRowsLaws.bend as Rows
import ./CodecRoofBinGateLaws.bend as Gate
import ./CodecRoofGridLaws.bend as Grid

# 225. Catalog row eligibility of the counted upper layout

# Guarantees: the physical row test of a histogram word agrees with the catalog's upper-band row test and the row-by-row grid predicate.
# Why it matters: the prefix count uses the same admissible upper rows as the structural codec.
law codec_roof_bin_rows_catalog_exact:
  for +others: Nat
  for +upper: Grid.Grid(1n+others,8n)
  {Gate.rows(Grid.native_columns(1n+others,8n,upper)) ==
    Rows.upper_gate(Catalog.measure(Grid.native_columns(1n+others,8n,upper))) : Bool} &
  {Gate.rows(Grid.native_columns(1n+others,8n,upper)) == Rows.columns(1n+others,8n,upper) : Bool}
