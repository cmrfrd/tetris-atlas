import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBandRowsLaws.bend as Rows
import ./CodecRoofBandStatsLaws.bend as Stats
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofJointBudgetLaws.bend as Join
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperTraceLaws.bend as Trace
import ./CodecRoofUpperWordsLaws.bend as Words
import ./CodecRoofWeightedPolynomialLaws.bend as Weighted
import ./ParityResidue.bend as Residue

# 239. Whole-board catalog budget from the native band label

def accepts(+area: Nat,+lower_cells: Nat,+cap: Nat,upper: Options.Metrics) -> Bool:
  Options.Metrics{holes,cells} = upper
  Join.accepts(area,holes,lower_cells,Terms.parity(Residue.bit(cells)),cap,2n)

# Guarantees: on a board whose columns reach the split, the counted upper label and lower population enforce the exact catalog hole and parity budget.
# Why it matters: for a ten-column board the prefix count can combine bands using the upper label without weakening the whole-board structural rule.
law codec_roof_catalog_budget_from_bands:
  for +rows: Nat
  for +width: Nat
  for +high: Nat
  for +board: Grid.Grid(width,Nat.add(rows,high))
  for +cap: Nat
  for +inside: {Nat.is_le(Nat.add(rows,high),32n) == True{} : Bool}
  for tall: Roof.Tall(rows,Grid.native_columns(width,Nat.add(rows,high),board))
  for modulus: {Weighted.modulus(width) == 2n : Nat}
  {accepts(Weighted.area(rows,width),Stats.lower_cells(width,rows,high,board),cap,
    Trace.measure(Upper.shifted_layout(rows,Grid.native_columns(width,Nat.add(rows,high),board)),Options.Metrics{0n,0n})) ==
    Rows.budget(width,cap,Catalog.measure(Grid.native_columns(width,Nat.add(rows,high),board))) : Bool}
