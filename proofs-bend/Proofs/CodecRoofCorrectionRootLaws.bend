import Base
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofCorrectionCountLaws.bend as Count
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row

# 276. Full-height prefix count through row correction

def weighted_prefix(+prefix: +List<Bool>,+cap: Nat) -> Nat:
  +fixed = Upper.masks(10n,prefix)
  Count.weighted_schedule(Assembly.assembled_model(12n,10n,fixed),cap,Frontier.compile(),fixed)

# Guarantees: the exact row-correction model of a full-height prefix counts the complete schedule with canonical terminal weights.
# Why it matters: the public correction receipt and the canonical traversal now use the same compiled prefix and lower coefficients.
law codec_roof_corrected_prefix_weight_exact:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +fuel: Nat
  {Row.model(~Bound.RowQuery,~Relaxed.population,Bound.RowQuery{Relaxed.full_height(cap),Upper.masks(10n,prefix),cap,fuel},7n,0,0) ==
    weighted_prefix(prefix,cap) : Nat}
