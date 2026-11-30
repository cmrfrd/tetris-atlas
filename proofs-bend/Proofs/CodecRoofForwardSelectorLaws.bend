import Base
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofForwardModel.bend as Forward

# 173. Agreement of the roof representative selectors

# Guarantees: the scheduler's representative and the direct 33-shift selector give the same column for every original byte.
# Why it matters: this supplies the callback-agreement premise for the production count.
law codec_roof_backward_native_selector:
  for byte: Upper.Byte
  {Groups.representative(byte) == Forward.column(Forward.Representatives{33n},byte) : U32}
