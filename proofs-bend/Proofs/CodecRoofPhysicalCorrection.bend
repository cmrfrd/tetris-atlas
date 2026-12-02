import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ./CodecRoofChargedCorrection.bend as ChargedProof
import ./CodecRoofChargedCorrectionLaws.bend as Charged
import ./CodecRoofCorrectionLaws.bend as Correction
import ./CodecRoofCorrectionPopulation.bend as PopulationProof
import ./CodecRoofCorrectionPopulationLaws.bend as Population
import ./CodecRoofPhysicalCorrectionLaws.bend as Laws
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed

def Laws.codec_roof_charged_physical_receipt(prefix,cap,fuel,inside):
  %Population.codec_roof_corrected_population_exact(prefix,cap,fuel) :
    Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),_,
      Bound.corrected_charged_at(Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota()),Relaxed.full_height(cap),prefix,fuel))
  Charged.codec_roof_charged_corrected_canonical(~prefix,~cap,~fuel,inside)
