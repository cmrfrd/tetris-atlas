import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofBoardPairsLaws.bend as Pairs
import ./CodecRoofPairMembershipLaws.bend as Members
import ./CodecRoofWeightedPolynomialLaws.bend as Join

# 229. Complete pair-list occurrence of a playable board

def lower_target(+rows: Nat,+width: Nat,+prefix: +List<Bool>,board: Game.Board) -> Sweep.Target:
  +fixed = Upper.masks(width,prefix)
  Sweep.inspected(rows,1n+Join.area(rows,width),width,fixed,Sweep.native_rows(rows,fixed,Cells.columns(board)))

# Guarantees: given the compiled trace's equality to canonical geometry, a board's projected pair has its exact occurrence in the complete prefix list.
# Why it matters: the twelve-row, ten-column production case can classify a playable tall board without referring to its replay or its reserved-bin address.
law codec_roof_full_board_pair_occurrences:
  for +prefix: +List<Bool>
  for +board: Game.Board
  for +rows: Nat
  for +width: Nat
  for +cap: Nat
  for geometry: {Members.geometry(prefix,Upper.shifted_layout(12n,Cells.columns(board))) == Roof.excluded(board) : Bool}
  {Pairs.copies(Members.pair(lower_target(rows,width,prefix,board),Upper.shifted_layout(12n,Cells.columns(board))),
    Pairs.all_pairs(prefix,rows,width,cap,Upper.masks(width,prefix))) ==
    Members.expected(Join.area(rows,width),cap,Join.modulus(width),Upper.shifted_layout(12n,Cells.columns(board)),
      lower_target(rows,width,prefix,board),Roof.excluded(board)) : Nat}
