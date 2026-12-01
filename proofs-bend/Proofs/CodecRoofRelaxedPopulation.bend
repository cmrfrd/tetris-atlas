import ../Tetris/CodecRoofBound.bend as Bound
import ./CodecRoofJointBudget.bend as BudgetProof
import ./CodecRoofMerge.bend as MergeProof
import ./CodecRoofRelaxedPopulationLaws.bend as Laws
import ./CodecRoofRowPartition.bend as RowProof
import ./CodecRoofRowPartitionLaws.bend as Row

def Laws.codec_roof_relaxed_population_partition():
  Row.codec_roof_physical_row_partition(~Bound.RowQuery,~Laws.population)
