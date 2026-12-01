import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/Game.bend as Game
import ./CodecRoofCanonicalGate.bend as Gate
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofGridPopulationLaws.bend as Population
import ./CodecRoofPlayableGridLaws.bend as Playable
import ./CodecRoofPrefixLaws.bend as Prefix

# 246. Exact canonical roof occurrences in a physical prefix population

def tall(columns: +List<U32>) -> Bool:
  match columns:
    case Nil{}: True{}
    case Con{head,tail}: Bool.and(Nat.is_le(17n,Game.height(head)),tall(tail))

def eligible(+prefix: +List<Bool>,+cap: Nat,+grid: Grid.Grid(10n,20n)) -> Bool:
  +cols = Grid.native_columns(10n,20n,grid)
  Gate.eligible(tall(cols),Prefix.observed(10n,prefix,cols),
    Roof.excluded(Playable.game(grid)),Catalog.accepts_stats(10n,cap,Catalog.measure(cols)))

# Guarantees: the explicit prefix population contains a physical board once exactly when its playable height domain, prefix, canonical roof exclusion and catalog gates all pass.
# Why it matters: the reference counter counts the actual excluded-board set, with no missing boards, duplicates or extra restrictions from the native band split.
law codec_roof_canonical_grid_occurrences:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +grid: Grid.Grid(10n,20n)
  {Population.copies(12n,10n,grid,Population.population(prefix,12n,cap)) ==
    Board.size(eligible(prefix,cap,grid)) : Nat}
