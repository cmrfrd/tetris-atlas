import Base
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofGridPopulationLaws.bend as Population
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row

# 279. Corrected prefix counts of physical boards

def physical_count(+prefix: +List<Bool>,+cap: Nat) -> Nat:
  List.length(&2,Population.FullGrid(12n,10n),Population.population(prefix,12n,cap))

# Guarantees: the native row-correction model counts the canonical population of excluded physical boards at every full-height prefix.
# Why it matters: the counted objects are boards, with the same exact membership as the checked canonical roof predicate.
law codec_roof_corrected_population_exact:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +fuel: Nat
  {Row.model(~Bound.RowQuery,~Relaxed.population,Bound.RowQuery{Relaxed.full_height(cap),Upper.masks(10n,prefix),cap,fuel},7n,0,0) ==
    physical_count(prefix,cap) : Nat}
