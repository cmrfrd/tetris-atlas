import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofCorrectionCount.bend as CountProof
import ./CodecRoofCorrectionCountLaws.bend as Count
import ./CodecRoofCorrectionRootLaws.bend as Laws

def Laws.codec_roof_corrected_prefix_weight_exact(prefix,cap,fuel):
  +fixed = Upper.masks(10n,prefix)
  Count.codec_roof_corrected_schedule_exact(Assembly.assembled_model(12n,10n,fixed),cap,Frontier.compile(),fixed)
