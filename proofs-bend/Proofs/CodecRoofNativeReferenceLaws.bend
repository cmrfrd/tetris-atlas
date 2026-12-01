import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofForwardModel.bend as Forward
import ./CodecRoofNativePrefix.bend as Native
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofReferenceLabelLaws.bend as Reference

# 178. Native backward counts in the reference prefix histogram

# Guarantees: every reserved reference histogram read equals the direct count with the native selector and merge projection.
# Why it matters: the reference and the completed native spectrum share the same checked count expression.
law codec_roof_prefix_reference_native_score:
  for ~same: @+byte: Upper.Byte -> {Groups.representative(byte) == Forward.column(Forward.Representatives{33n},byte) : U32}
  for +prefix: +List<Bool>
  for +cap: Nat
  for +holes: Nat
  for +odd: Bool
  for +geometric: {Nat.is_le(holes,70n) == True{} : Bool}
  for +capped: {Nat.is_le(holes,cap) == True{} : Bool}
  Raw.Ready(Reference.query(cap,holes,odd),Native.count(prefix,cap,holes,odd,Frontier.compile()),Reference.table(prefix,cap))
