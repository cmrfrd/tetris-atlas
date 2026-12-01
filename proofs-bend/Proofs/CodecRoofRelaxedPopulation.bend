import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofCorrectionGuards.bend as GuardsProof
import ./CodecRoofCorrectionGuardsLaws.bend as Guards
import ./CodecRoofJointBudget.bend as BudgetProof
import ./CodecRoofMerge.bend as MergeProof
import ./CodecRoofRelaxedPopulationLaws.bend as Laws
import ./CodecRoofRowPartition.bend as RowProof
import ./CodecRoofRowPartitionLaws.bend as Row

def Laws.codec_roof_relaxed_population_partition():
  Row.codec_roof_physical_row_partition(~Bound.RowQuery,~Laws.population)

def Laws.codec_roof_corrected_relaxed_population(quota,prefix,cap,fuel,leaf_sound,enough):
  Guards.codec_roof_corrected_from_leaf_counts(~Row.model(~Bound.RowQuery,~Laws.population),
    ~Laws.codec_roof_relaxed_population_partition(),~quota,~Laws.full_height(cap),~Upper.masks(10n,prefix),
    ~cap,~fuel,~leaf_sound,enough)

def Laws.codec_roof_charged_corrected_relaxed_population(quota,prefix,cap,fuel,leaf_sound,enough):
  Guards.codec_roof_corrected_with_leaf_counts(~Bound.charged_leaf,~Guards.codec_roof_charged_conflicting_leaf_zero(),
    ~Row.model(~Bound.RowQuery,~Laws.population),~Laws.codec_roof_relaxed_population_partition(),~quota,~Laws.full_height(cap),
    ~Upper.masks(10n,prefix),~cap,~fuel,~leaf_sound,enough)
