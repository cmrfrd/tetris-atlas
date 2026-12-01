import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/Solid.bend as Solid
import ./CodecPrefixChargeLaws.bend as Prefix
import ./CodecResidualBudgetLaws.bend as Budget
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecResidualResidueLaws.bend as Observe

# 311. Natural-number structural admission

def allows(mask: Prefix.PackedColumns,holes_ok: Bool,residue_ok: Bool) -> Bool:
  Prefix.PackedColumns{common,occupied,_} = mask
  Bool.and(U32.is_zero(common),Bool.and(Solid.column_prefix(occupied),Bool.and(holes_ok,residue_ok)))

def natural(+key: Catalog.Key,+prefix: +List<Bool>) -> Bool:
  Catalog.CodecKey{Catalog.Dimensions{+columns,_},+rows,cap} = key
  allows(Columns.observe(columns,rows,prefix,Columns.seed(rows),0),
    Nat.is_le(Budget.prefix_holes(columns,rows,prefix),cap),
    Nat.is_eq(Nat.mod(Observe.cells(Catalog.width(key),prefix),Catalog.cell_modulus(Observe.catalog_remainder(key))),0n))

# Guarantees: the native acceptance flags equal the physical mask gates and the natural hole-cap and occupancy tests for every supported key.
# Why it matters: the packed budget and residue tests can be replaced by ordinary catalog arithmetic when comparing the two board languages.
law codec_residual_catalog_natural_acceptance:
  for +key: Catalog.Key
  for +prefix: +List<Bool>
  for +valid: {Catalog.valid(key) == True{} : Bool}
  {Residual.accepts(Observe.reached(key,prefix)) == natural(key,prefix) : Bool}
