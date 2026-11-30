import Base
import ../Tetris/CodecRoofUpper.bend as Upper

# 134. Hole bound for every byte selected by native masks

# Guarantees: every upper byte selected by any required and forbidden masks has at most seven holes.
# Why it matters: the theorem covers the complete native 16–255 byte domain, including row-correction masks.
law codec_roof_upper_options_bounded:
  for +yes: U32
  for +no: U32
  {Upper.bytes_bounded(Upper.options(240n,yes,no)) == True{} : Bool}
