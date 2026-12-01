import Base
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofCanonicalPopulation.bend as PopulationProof
import ./CodecRoofCanonicalReadout.bend as ReadoutProof
import ./CodecRoofCanonicalReadoutLaws.bend as Readout
import ./CodecRoofCorrectionPopulationLaws.bend as Laws
import ./CodecRoofCorrectionRoot.bend as RootProof
import ./CodecRoofCorrectionRootLaws.bend as Root
import ./CodecRoofGridPopulationLaws.bend as Population
import ./CodecRoofLayoutWeightLaws.bend as Layout
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row

def Laws.codec_roof_corrected_population_exact(prefix,cap,fuel):
  +fixed = Upper.masks(10n,prefix)
  +model = Assembly.assembled_model(12n,10n,fixed)
  +weighted = Root.weighted_prefix(prefix,cap)
  +count = Layout.layout_total(prefix,model,120n,cap,2n,1n+Nat.min(70n,cap),0n,0n)
  +physical = Laws.physical_count(prefix,cap)
  +corrected = Row.model(~Bound.RowQuery,~Relaxed.population,Bound.RowQuery{Relaxed.full_height(cap),fixed,cap,fuel},7n,0,0)
  Equal.trans(Nat,corrected,weighted,physical,Root.codec_roof_corrected_prefix_weight_exact(prefix,cap,fuel),
    Equal.sym(Nat,physical,weighted,Equal.trans(Nat,physical,count,weighted,
      Population.codec_roof_grid_population_length(prefix,12n,cap),Readout.codec_roof_canonical_layout_weight_exact(model,prefix,cap))))
