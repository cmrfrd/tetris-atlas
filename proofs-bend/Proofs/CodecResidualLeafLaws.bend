import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ./CodecPrefixChargeLaws.bend as Prefix
import ./CodecResidualBudgetLaws.bend as Budget
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecResidualResidueLaws.bend as Observe

# 313. Agreement of the catalog and residual leaf checks

def with_totals(packed: Prefix.PackedColumns,cells: Nat,holes: Nat) -> Catalog.BoardStats:
  Prefix.PackedColumns{common,occupied,_} = packed
  Catalog.Stats{common,occupied,cells,holes}

def observed_stats(+rows: Nat,+words: +List<Word(rows)>,initial: Catalog.BoardStats) -> Catalog.BoardStats:
  Catalog.Stats{common,occupied,cells,holes} = initial
  +columns = List.length(&2,Word(rows),words)
  +bits = Columns.flatten(rows,words)
  with_totals(Columns.masks(rows,words,common,occupied),Nat.add(cells,Observe.cells(Nat.mul(columns,rows),bits)),
    Nat.add(holes,Budget.prefix_holes(columns,rows,bits)))

# Guarantees: the streaming structural rule and catalog rule have the same result for every full-width board under every supported key.
# Why it matters: the residual reference tree can count exactly the structural catalog's boards in the same bit order.
law codec_residual_catalog_structural_exact:
  for +key: Catalog.Key
  for +word: Word(Catalog.width(key))
  for +valid: {Catalog.valid(key) == True{} : Bool}
  {Residual.evaluate(Catalog.width(key),Residual.rules(key),Residual.initial(key),word) ==
    Catalog.structural(key,Codec.collect(Catalog.width(key),[],word)) : Bool}
