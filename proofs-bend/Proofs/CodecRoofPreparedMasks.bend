import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofPreparedMasksLaws.bend as Laws
import ./CodecRoofRelaxedMasks.bend as MaskProof
import ./CodecRoofRelaxedMasksLaws.bend as Masked
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row
import ./CodecRoofRepresentative.bend as RepProof
import ./CodecRoofRepresentativeLaws.bend as Rep

def prepare_call(+fixed: +List<Count.Fixed>,+cap: Nat,+fuel: Nat,+shapes: +List<+List<Game.Shape>>,+border: Frontier.Border) ->
  {Relaxed.prepared(Bound.RowQuery{Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},fixed,cap,fuel},Frontier.Plan{shapes,border}) ==
    Relaxed.from_stages(Relaxed.Query{Assembly.assembled_model(12n,10n,fixed),cap,border},Upper.stages(Upper.columns(fixed),shapes)) : +List<Row.Entry>}:
  {==}

def Laws.codec_roof_relaxed_prepared_masked_mass(fixed,cap,fuel,shapes,border,ones,zeros):
  +query : Relaxed.Query = Relaxed.Query{Assembly.assembled_model(12n,10n,fixed),cap,border}
  +masked = Relaxed.from_stages(query,Upper.stages(Bound.columns(fixed,ones,zeros),shapes))
  +plain = Relaxed.from_stages(query,Upper.stages(Upper.columns(fixed),shapes))
  +reference = Relaxed.prepared(Bound.RowQuery{Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},fixed,cap,fuel},Frontier.Plan{shapes,border})
  %Equal.sym(+List<Row.Entry>,reference,plain,prepare_call(fixed,cap,fuel,shapes,border)) :
    {Relaxed.mass(masked) == Row.count(0n,ones,zeros,_) : Nat}
  Masked.codec_roof_relaxed_masked_mass(fixed,shapes,query,ones,zeros)

def plan_parts(+plan: Frontier.Plan) -> {Frontier.Plan{Rep.checks(plan),Rep.border(plan)} == plan : Frontier.Plan}:
  match plan:
    case Frontier.Plan{_,_}: {==}

def Laws.codec_roof_prepared_plan_mass(fixed,cap,fuel,ones,zeros,plan):
  +context : Bound.RowQuery = Bound.RowQuery{Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},fixed,cap,fuel}
  +reference = Relaxed.mass(Relaxed.from_stages(Relaxed.Query{Assembly.assembled_model(12n,10n,fixed),cap,Rep.border(plan)},
    Upper.stages(Bound.columns(fixed,ones,zeros),Rep.checks(plan))))
  %plan_parts(plan) : {reference == Row.count(0n,ones,zeros,Relaxed.prepared(context,_)) : Nat}
  Laws.codec_roof_relaxed_prepared_masked_mass(fixed,cap,fuel,Rep.checks(plan),Rep.border(plan),ones,zeros)
