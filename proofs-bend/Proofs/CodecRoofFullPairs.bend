import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofBoardPairsLaws.bend as Pairs
import ./CodecRoofFullPairsLaws.bend as Laws
import ./CodecRoofPairMembership.bend as MemberProof
import ./CodecRoofPairMembershipLaws.bend as Members
import ./CodecRoofWeightedPolynomialLaws.bend as Join

def Laws.codec_roof_full_board_pair_occurrences(prefix,board,rows,width,cap,geometry):
  +fixed = Upper.masks(width,prefix)
  +top = Upper.shifted_layout(12n,Cells.columns(board))
  +target = Laws.lower_target(rows,width,prefix,board)
  +area = Join.area(rows,width)
  +modulus = Join.modulus(width)
  +observed = Members.geometry(prefix,top)
  +canonical = Roof.excluded(board)
  +old = Members.expected(area,cap,modulus,top,target,observed)
  +new = Members.expected(area,cap,modulus,top,target,canonical)
  Equal.trans(Nat,Pairs.copies(Members.pair(target,top),Pairs.all_pairs(prefix,rows,width,cap,fixed)),old,new,
    Members.codec_roof_physical_pair_occurrences(prefix,top,rows,width,fixed,Sweep.native_rows(rows,fixed,Cells.columns(board)),cap),
    Equal.cong(Bool,Nat,gate => Members.expected(area,cap,modulus,top,target,gate),observed,canonical,geometry))
