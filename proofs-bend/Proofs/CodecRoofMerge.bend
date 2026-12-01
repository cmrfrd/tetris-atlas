import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./ParityResidue.bend as Residue
import ./CodecRoofMergeLaws.bend as Laws

def Laws.codec_roof_merge_window_exact(before, column):
  Upper.Cursor{Upper.Tail{_, _, _}, _, _, _, _, _} = before
  {==}

def Laws.codec_roof_merge_column_exact(before, column, byte):
  Upper.Cursor{Upper.Tail{_, _, _}, _, _, _, _, _} = before
  Upper.Byte{_, _, _} = byte
  {==}

def zero_fits(+cap: Nat) -> {Nat.is_le(0n,cap) == True{} : Bool}:
  match cap:
    case 0n: {==}
    case 1n+_: {==}

def Laws.codec_roof_merge_terminal_exact(before, holes, cells, cap, border, fits):
  Upper.Cursor{+tail, +runs, +common, +occupied, _, _} = before
  +rows = Bool.and(U32.is_zero(common), U32.is_eq(occupied, 255))
  +geometry = Bool.and(Frontier.separated(runs), Bool.not(Upper.at_wall(tail, border)))
  Equal.cong(Bool,Bool, allow => Bool.and(rows,Bool.and(allow,geometry)),
    Nat.is_le(0n,cap), Nat.is_le(holes,cap),
    Equal.trans(Bool,Nat.is_le(0n,cap),True{},Nat.is_le(holes,cap),zero_fits(cap),
      Equal.sym(Bool,Nat.is_le(holes,cap),True{},fits)))

def xor_zero(+odd: Bool) -> {odd == Bool.xor(odd,False{}) : Bool}:
  match odd:
    case False{}: {==}
    case True{}: {==}

def parity(+n: Nat) -> Bool:
  Nat.is_eq(Nat.mod(n,2n),1n)

def parity_pair(+n: Nat) -> {parity(2n+n) == parity(n) : Bool}:
  Equal.cong(Nat,Bool, cells => Nat.is_eq(cells,1n), Nat.mod(2n+n,2n), Nat.mod(n,2n), Residue.pair(n))

def flip_parity(+added: Nat) -> {parity(1n+added) == Bool.xor(parity(added),True{}) : Bool}:
  match added:
    case 0n: {==}
    case 1n: {==}
    case 2n+n:
      +previous = Bool.xor(parity(n),True{})
      Equal.trans(Bool, parity(3n+n), parity(1n+n), Bool.xor(parity(2n+n),True{}), parity_pair(1n+n),
        Equal.trans(Bool, parity(1n+n), previous, Bool.xor(parity(2n+n),True{}), flip_parity(n),
          Equal.cong(Bool,Bool, bit => Bool.xor(bit,True{}), parity(n), parity(2n+n),
            Equal.sym(Bool,parity(2n+n),parity(n),parity_pair(n)))))

def Laws.codec_roof_merge_parity_exact(added, odd):
  match odd:
    case False{}: xor_zero(parity(added))
    case True{}: flip_parity(added)

def Laws.codec_roof_relaxed_window_exact(before, column):
  Upper.Cursor{Upper.Tail{_,_,_},_,_,_,_,_} = before
  {==}

def Laws.codec_roof_relaxed_step_exact(before, column, byte):
  Upper.Cursor{Upper.Tail{_,_,_},_,_,_,_,_} = before
  Upper.Byte{_,_,_} = byte
  {==}

def Laws.codec_roof_relaxed_terminal_exact(before, cap, border):
  Upper.Cursor{+tail,+runs,_,_,_,_} = before
  Equal.cong(Bool,Bool,fits => Bool.and(fits,Bool.and(Frontier.separated(runs),Bool.not(Upper.at_wall(tail,border)))),
    Nat.is_le(0n,cap),True{},zero_fits(cap))

def Laws.codec_roof_relaxed_same_ceiling_step(before,column,left,right,same):
  Upper.Cursor{Upper.Tail{_,+b,+c},+runs,_,_,_,_} = before
  Upper.Byte{+bits,_,_} = left
  Upper.Byte{+other,_,_} = right
  Equal.cong(Bool,Merge.Key, ceiling => Merge.Geometry{Upper.Tail{b,c,column},Frontier.mark(runs,ceiling),0,255},
    Cells.cell(U32.shln(bits,12n),19n),Cells.cell(U32.shln(other,12n),19n),same)
