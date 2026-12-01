import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row
import ./CodecRoofRepresentativeLaws.bend as Rep

# 267. Prepared masked row-correction counts

# Guarantees: the weighted masked population for a full-height row query equals its row-correction model at zero mixed rows.
# Why it matters: native leaves and recursive correction use the same fixed lower band and compiled upper geometry.
law codec_roof_relaxed_prepared_masked_mass:
  for +fixed: +List<Count.Fixed>
  for +cap: Nat
  for +fuel: Nat
  for +shapes: +List<+List<Game.Shape>>
  for +border: Frontier.Border
  for +ones: U32
  for +zeros: U32
  {Relaxed.mass(Relaxed.from_stages(Relaxed.Query{Assembly.assembled_model(12n,10n,fixed),cap,border},
      Upper.stages(Bound.columns(fixed,ones,zeros),shapes))) ==
    Row.count(0n,ones,zeros,Relaxed.prepared(Bound.RowQuery{Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},fixed,cap,fuel},
      Frontier.Plan{shapes,border})) : Nat}

# Guarantees: one compiled plan supplies both the masked scan geometry and the prepared row query at zero mixed rows.
# Why it matters: the recursive caller can compare its leaf count without evaluating and comparing full copies of the plan.
law codec_roof_prepared_plan_mass:
  for +fixed: +List<Count.Fixed>
  for +cap: Nat
  for +fuel: Nat
  for +ones: U32
  for +zeros: U32
  for +plan: Frontier.Plan
  {Relaxed.mass(Relaxed.from_stages(Relaxed.Query{Assembly.assembled_model(12n,10n,fixed),cap,Rep.border(plan)},
    Upper.stages(Bound.columns(fixed,ones,zeros),Rep.checks(plan)))) ==
    Row.count(0n,ones,zeros,Relaxed.prepared(Bound.RowQuery{Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},fixed,cap,fuel},plan)) : Nat}
