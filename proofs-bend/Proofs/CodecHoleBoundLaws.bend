import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/Game.bend as Game
import ../Tetris/Solid.bend as Solid

# 41. Codec hole bounds

def packed_holes(+column: U32) -> Nat:
  Nat.sub(Game.height(column), Cells.column_count(column))

def charged(stats: Catalog.BoardStats) -> Nat:
  Catalog.Stats{common, occupied, cells, holes} = stats
  holes

def board_holes(columns: Nat, rows: Nat, bits: +List<Bool>) -> Nat:
  charged(Catalog.measure(Catalog.columns(columns, rows, bits)))

def uncapped(column_count: Nat, stats: Catalog.BoardStats) -> Bool:
  Catalog.Stats{common, occupied, total, holes} = stats
  Bool.and(U32.is_zero(common), Bool.and(Solid.column_prefix(occupied),
    Nat.is_eq(Nat.mod(total, Catalog.cell_modulus(Nat.mod(column_count, 4n))), 0n)))

def without_hole_cap(key: Catalog.Key, bits: +List<Bool>) -> Bool:
  Catalog.CodecKey{Catalog.Dimensions{+columns, playable}, rows, cap} = key
  uncapped(columns, Catalog.measure(Catalog.columns(columns, rows, bits)))

def restored_cap(prefix: Factored.Prefix) -> Nat:
  Factored.TailFactors{modulus, suffix, cap, need, ones, zeros, common, occupied, cache} = prefix
  cap

def already_paid(+current: U32) -> Nat:
  Nat.sub(Game.height(current), U32.popcount(current))

# Guarantees: the catalog's mask builder never produces a column taller than the requested rows.
# Why it matters: every column built from board input is subject to the same geometric bound.
law codec_catalog_mask_height:
  for +rows: Nat
  for +bits: +List<Bool>
  {Nat.is_le(Game.height(Catalog.mask(rows, bits)), rows) == True{} : Bool}

# Guarantees: within a given number of rows, a column contains at most rows minus one holes.
# Why it matters: a nonempty column reserves one cell for its highest occupied row.
law codec_packed_column_hole_bound:
  for +rows: Nat
  for +column: U32
  for fits: {Nat.is_le(Game.height(column), rows) == True{} : Bool}
  {Nat.is_le(packed_holes(column), Nat.sub(rows, 1n)) == True{} : Bool}

# Guarantees: summing the catalog's measured holes fits the per-column geometric bound.
# Why it matters: the global bound applies to any input bits, including an empty board.
law codec_catalog_holes_bounded:
  for +columns: Nat
  for +rows: Nat
  for +bits: +List<Bool>
  {Nat.is_le(board_holes(columns, rows, bits), Nat.mul(columns, Nat.sub(rows, 1n))) == True{} : Bool}

# Guarantees: a cap at or above the geometric bound can be erased from the catalog predicate.
# Why it matters: a saturated cap retains exactly the structural language determined by rows and residue.
law codec_catalog_saturated_cap_exact:
  for +columns: Nat
  for +playable: Nat
  for +rows: Nat
  for +cap: Nat
  for +bits: +List<Bool>
  for enough: {Nat.is_le(Nat.mul(columns, Nat.sub(rows, 1n)), cap) == True{} : Bool}
  {Catalog.structural(Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, cap}, bits) ==
    uncapped(columns, Catalog.measure(Catalog.columns(columns, rows, bits))) : Bool}

# Guarantees: under a saturated cap, the entire counted reference tree agrees with dropping the cap.
# Why it matters: capacity, every prefix count, and dense ID order remain the same.
law codec_catalog_saturated_table_exact:
  for +columns: Nat
  for +playable: Nat
  for +rows: Nat
  for +cap: Nat
  for +remaining: Nat
  for +prefix: +List<Bool>
  for +enough: {Nat.is_le(Nat.mul(columns, Nat.sub(rows, 1n)), cap) == True{} : Bool}
  {Board.build(~Catalog.Key, ~Catalog.structural, remaining,
      Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, cap}, prefix) ==
    Board.build(~Catalog.Key, ~without_hole_cap, remaining,
      Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, cap}, prefix) : Board.Table<remaining>}

# Guarantees: the executable cutoff keeps hole tracking exactly while the cap is below the geometric bound.
# Why it matters: this checks both the safe side of the cutoff and that the shortcut actually activates.
law codec_sweep_tracks_holes_exact:
  for +rows: Nat
  for +suffix: Nat
  for +cap: Nat
  {Sweep.tracks_holes(rows, suffix, cap) == Bool.not(Nat.is_le(Nat.mul(1n+suffix, Nat.sub(rows, 1n)), cap)) : Bool}

# Guarantees: if the row-sweep cutoff erases its restored cap, every unfinished rectangle fits that cap.
# Why it matters: no completion can be excluded solely by the hole count in this branch.
law codec_sweep_saturated_completion_budget:
  for +rows: Nat
  for +suffix: Nat
  for +cap: Nat
  for +bits: +List<Bool>
  for untracked: {Sweep.tracks_holes(rows, suffix, cap) == False{} : Bool}
  {Nat.is_le(board_holes(1n+suffix, rows, bits), cap) == True{} : Bool}

# Guarantees: charging only the remaining holes is equivalent to comparing the full charge against the restored budget.
# Why it matters: both the incremental budget check and the row transfer can use the same measured completion.
law codec_restored_hole_budget_equiv:
  for +completion: Nat
  for +paid: Nat
  for +left: Nat
  {Nat.is_le(Nat.sub(completion, paid), left) ==
    Nat.is_le(completion, Nat.add(left, paid)) : Bool}

# Guarantees: when the executable cutoff omits the cap, the measured completed holes minus the prefix charge fit the original remaining budget.
# Why it matters: restoring the charge for a partially fixed column cannot introduce a budget rejection in the unrestricted path.
law codec_sweep_restored_budget_exact:
  for +rows: Nat
  for +suffix: Nat
  for +modulus: Nat
  for +open: Nat
  for +common: U32
  for +occupied: U32
  for +current: U32
  for +left: U32
  for +residue: U32
  for +bits: +List<Bool>
  for untracked: {Sweep.tracks_holes(rows, suffix, restored_cap(Factored.prefix_factors(rows, modulus, suffix, open,
    common, occupied, current, left, residue, Factors.OnDemand{}))) == False{} : Bool}
  {Nat.is_le(Nat.sub(board_holes(1n+suffix, rows, bits), already_paid(current)), U32.to_nat(left)) == True{} : Bool}
