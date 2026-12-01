import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofBinGateLaws.bend as Gate
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofTopLaws.bend as Top
import ./CodecRoofUpperMembershipLaws.bend as Members
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperPhysicalBinLaws.bend as Physical
import ./CodecRoofUpperTraceLaws.bend as Trace
import ./CodecRoofUpperWordsLaws.bend as Words

# 224. Full-board exclusion in the reserved upper bins

# Guarantees: a playable tall board's upper layout occurs once in its compatible prefix bin exactly when the physical gates and the canonical full-board exclusion pass.
# Why it matters: each qualifying upper layout contributes one copy for every compatible lower-row completion.
law codec_roof_full_board_bin_occurrences:
  for +prefix: +List<Bool>
  for +board: Game.Board
  for +cap: Nat
  for +holes: Nat
  for +odd: Bool
  for +live: {Game.is_lost(board) == False{} : Bool}
  for +tall: Roof.Tall(17n,Cells.columns(board))
  for +fits: {Upper.fits_masks(12n,Upper.masks(10n,prefix),Top.upper_layout(board)) == True{} : Bool}
  for geometric: {Nat.is_le(holes,70n) == True{} : Bool}
  for capped: {Nat.is_le(holes,cap) == True{} : Bool}
  {Members.copies(Top.upper_layout(board),Words.from_prefix(prefix,cap,U32.from_nat(Bucket.slot(holes,odd)),Frontier.compile())) ==
    Gate.accepted(Physical.bin(cap,holes,odd,Frontier.compile()),Trace.measure(Top.upper_layout(board),Options.Metrics{0n,0n}),
      Gate.rows(Top.upper_layout(board)),Roof.excluded(board)) : Nat}
