import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/Game.bend as Game
import ./CodecBinomialLaws.bend as Binomial

# 90. Counting completions of a fixed column profile word

def column_heights(masks: +List<U32>) -> Nat:
  match masks:
    case Nil{}: 0n
    case Con{column, rest}: Nat.add(Game.height(column), column_heights(rest))

def cells(stats: Catalog.BoardStats) -> Nat:
  Catalog.Stats{common, occupied, cells, holes} = stats
  cells

def holes(stats: Catalog.BoardStats) -> Nat:
  Catalog.Stats{common, occupied, cells, holes} = stats
  holes

# Guarantees: the actual catalog's hole count is the sum of column heights minus the occupied-cell count.
# Why it matters: once the profiles fix the heights, the row count needs only one coefficient index for both cells and holes.
law codec_roof_catalog_holes_exact:
  for +masks: +List<U32>
  {holes(Catalog.measure(masks)) == Nat.sub(column_heights(masks), cells(Catalog.measure(masks))) : Nat}

# Guarantees: the actual terminal coefficient selection enforces the catalog's hole budget and cell residue.
# Why it matters: the sweep can convert a hole cap to a minimum population without an off-by-one error.
law codec_roof_count_terminal_exact:
  for +area: Nat
  for +occupied: Nat
  for +cap: Nat
  for +modulus: Nat
  {Count.accept_total(occupied, Nat.sub(area, cap), modulus) ==
    Bool.and(Nat.is_le(Nat.sub(area, occupied), cap), Nat.is_eq(Nat.mod(occupied, modulus), 0n)) : Bool}

# Guarantees: the row generator uses one exact binomial coefficient for each permitted population.
# Why it matters: the width check rejects full and empty rows before multiplying independent row choices.
law codec_roof_count_row_factors_exact:
  for +width: Nat
  for +fixed: Nat
  for +free: Nat
  {Count.factor(width, Count.Row{fixed, free}) ==
    Count.row_terms(width, fixed, Binomial.weighted_fillings(free, 0n, free, 0n, 1n, 0n, [])) : +List<Count.Term>}

# Guarantees: at feasible row populations, the profile transfer's gate is the structural row gate below the known maximum height.
# Why it matters: the count excludes both full rows and internal empty rows, including when a prefix pins them.
law codec_roof_count_row_gate_exact:
  for +width: Nat
  for +fixed: Nat
  for +free_filled: Nat
  for fits: {Nat.is_le(Nat.add(fixed, free_filled), width) == True{} : Bool}
  {Count.allowed(width, fixed, free_filled) == Free.allows_row(width, Nat.add(fixed, free_filled), True{}, False{}, True{}) : Bool}
