import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpperRange.bend as Range
import ./CodecRoofCorrectionLaws.bend as Correction
import ./CodecRoofRangeConfigured.bend as ConfiguredProof
import ./CodecRoofRangeConfiguredLaws.bend as Configured
import ./CodecRoofRangePhysical.bend as PhysicalProof
import ./CodecRoofRangePhysicalLaws.bend as Physical
import ./CodecRoofRangePhysicalReceiptLaws.bend as Laws
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed

def Laws.codec_roof_range_physical_receipt(prefix,cap,fuel,column,limit,inside,selected):
  %Physical.codec_roof_range_physical_count(prefix,cap,fuel,column,limit) :
    Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),_,
      Range.count_config(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
        Bound.charged_config(Relaxed.full_height(cap),Bool.and(Nat.is_le(List.length(&2,Bool,prefix),200n),Nat.is_lt(column,10n))),
        prefix,column,limit,fuel))
  Configured.codec_roof_range_configured_count(~prefix,~cap,~fuel,~column,~limit,inside,selected)
