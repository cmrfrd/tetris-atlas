import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/Solid.bend as Solid
import ./Arithmetic.bend as A
import ./CodecRoofBandRows.bend as Band
import ./CodecRoofGrid.bend as GridProof
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofPrefix.bend as Marker
import ./Solid.bend as SolidProof
import ./CodecRowSweepRowMasksLaws.bend as Laws

def empty_after(skip: Nat) -> {Laws.zero_after(0n,WNil{},skip) == True{} : Bool}:
  match skip:
    case 0n: {==}
    case 1n+k: {==}

def pad_after(n: Nat,+word: Word(n),+skip: Nat) ->
  {Laws.zero_after(1n+n,Word.shr.pad(n,word),skip) == Laws.zero_after(n,word,skip) : Bool}:
  match n word skip:
    case 0n WNil{} 0n: {==}
    case 0n WNil{} 1n+k: empty_after(k)
    case 1n+k WCon{False{},tail} 0n: pad_after(k,tail,0n)
    case 1n+k WCon{True{},_} 0n: {==}
    case 1n+k WCon{_,tail} 1n+r: pad_after(k,tail,r)

def shift_word(n: Nat,+word: Word(n),+skip: Nat) ->
  {Laws.zero_after(n,Word.shr(n,word),skip) == Laws.zero_after(n,word,1n+skip) : Bool}:
  match n word:
    case 0n WNil{}: empty_after(skip)
    case 1n+k WCon{_,tail}: pad_after(k,tail,skip)

def word_bits(bits: U32) -> Word(32n):
  U32{word} = bits
  word

def skip_low(+bits: U32,+skip: Nat) ->
  {Laws.zero_after(32n,word_bits(U32.shr(bits)),skip) == Laws.zero_after(32n,word_bits(bits),1n+skip) : Bool}:
  match bits:
    case U32{word}: shift_word(32n,word,skip)

def shifted_zero(+column: U32,+shift: Nat,+skip: Nat) ->
  {Laws.zero_after(32n,word_bits(U32.shrn(column,shift)),skip) ==
    Laws.zero_after(32n,word_bits(column),Nat.add(shift,skip)) : Bool}:
  match shift:
    case 0n: {==}
    case 1n++k:
      +after = U32.shrn(column,k)
      +rest = Laws.zero_after(32n,word_bits(after),1n+skip)
      +next = Laws.zero_after(32n,word_bits(column),Nat.add(k,1n+skip))
      +last = Laws.zero_after(32n,word_bits(column),Nat.add(1n+k,skip))
      Equal.trans(Bool,Laws.zero_after(32n,word_bits(U32.shr(after)),skip),rest,last,skip_low(after,skip),
        Equal.trans(Bool,rest,next,last,shifted_zero(column,k,1n+skip),
          Equal.cong(Nat,Bool,Laws.zero_after(32n,word_bits(column)),Nat.add(k,1n+skip),Nat.add(1n+k,skip),A.add_succ(k,skip))))

def zero_skip(n: Nat,skip: Nat) -> {Laws.zero_after(n,Word.zero(n),skip) == True{} : Bool}:
  match n skip:
    case 0n _: empty_after(skip)
    case 1n+k 0n: Band.zero_word(k)
    case 1n+k 1n+r: zero_skip(k,r)

def fit_after(dst: Nat,src: Nat,+word: Word(src),+skip: Nat,within: {Nat.is_le(src,dst) == True{} : Bool}) ->
  {Laws.zero_after(dst,Grid.fit(dst,src,word),skip) == Laws.zero_after(src,word,skip) : Bool}:
  match dst src word skip:
    case 0n 0n WNil{} _: {==}
    case 0n 1n+k _ _:
      Empty.absurd({Laws.zero_after(0n,WNil{},skip) == Laws.zero_after(1n+k,word,skip) : Bool},A.false_true(within))
    case 1n+k 0n WNil{} _:
      Equal.trans(Bool,Laws.zero_after(1n+k,Word.zero(1n+k),skip),True{},Laws.zero_after(0n,WNil{},skip),
        zero_skip(1n+k,skip),Equal.sym(Bool,Laws.zero_after(0n,WNil{},skip),True{},empty_after(skip)))
    case 1n+k 1n+j _ 0n: Band.zero_pad(1n+k,1n+j,word,within)
    case 1n+k 1n+j WCon{_,tail} 1n+r: fit_after(k,j,tail,r,within)

def native_zero(+column: U32) ->
  {U32.is_zero(column) == Solid.zero_bits(32n,word_bits(column)) : Bool}:
  match column:
    case U32{bits}: SolidProof.zero_exact(32n,bits)

def above_packed(+height: Nat,+word: Word(height),+skip: Nat,
  +fits: {Nat.is_le(height,32n) == True{} : Bool}) ->
  {U32.is_ne(U32.shrn(U32{Grid.fit(32n,height,word)},skip),0) ==
    Bool.not(Laws.zero_after(height,word,skip)) : Bool}:
  +column : U32 = U32{Grid.fit(32n,height,word)}
  +shifted = U32.shrn(column,skip)
  +raw = word_bits(shifted)
  +model = Laws.zero_after(height,word,skip)
  +at = Laws.zero_after(32n,word_bits(column),Nat.add(skip,0n))
  +physical = Laws.zero_after(32n,word_bits(column),skip)
  +zero = Solid.zero_bits(32n,raw)
  +exact = Equal.trans(Bool,zero,at,model,shifted_zero(column,skip,0n),
    Equal.trans(Bool,at,physical,model,Equal.cong(Nat,Bool,Laws.zero_after(32n,word_bits(column)),
      Nat.add(skip,0n),skip,A.add_zero(skip)),fit_after(32n,height,word,skip,fits)))
  Equal.cong(Bool,Bool,Bool.not,U32.is_zero(shifted),model,
    Equal.trans(Bool,U32.is_zero(shifted),zero,model,native_zero(shifted),exact))

def packed_bit(+height: Nat,+row: Nat,+word: Word(height),+inside: {Nat.is_lt(row,32n) == True{} : Bool}) ->
  {Cells.cell(U32{Grid.fit(32n,height,word)},row) == Cells.bit(height,word,row) : Bool}:
  GridProof.fit_cell(32n,height,word,row,inside)

def absent(+height: Nat,+row: Nat,+word: Word(height),+inside: {Nat.is_lt(row,32n) == True{} : Bool}) ->
  {U32.is_zero(U32.and(U32{Grid.fit(32n,height,word)},U32.shln(1,row))) == Bool.not(Cells.bit(height,word,row)) : Bool}:
  +column : U32 = U32{Grid.fit(32n,height,word)}
  Equal.trans(Bool,U32.is_zero(U32.and(column,U32.shln(1,row))),Bool.not(Cells.cell(column,row)),Bool.not(Cells.bit(height,word,row)),
    Marker.absent(column,row,inside),
    Equal.cong(Bool,Bool,Bool.not,Cells.cell(column,row),Cells.bit(height,word,row),packed_bit(height,row,word,inside)))

def present(+height: Nat,+row: Nat,+word: Word(height),+inside: {Nat.is_lt(row,32n) == True{} : Bool}) ->
  {U32.is_ne(U32.and(U32{Grid.fit(32n,height,word)},U32.shln(1,row)),0) == Cells.bit(height,word,row) : Bool}:
  +column : U32 = U32{Grid.fit(32n,height,word)}
  Equal.trans(Bool,U32.is_ne(U32.and(column,U32.shln(1,row)),0),Cells.cell(column,row),Cells.bit(height,word,row),
    Marker.present(column,row,inside),packed_bit(height,row,word,inside))

def Laws.codec_row_sweep_row_masks_physical(height,row,ones,zeros,common,occupied,fits,inside):
  +bit = U32.shln(1,row)
  +packed_ones : U32 = U32{Grid.fit(32n,height,ones)}
  +packed_zeros : U32 = U32{Grid.fit(32n,height,zeros)}
  +packed_common : U32 = U32{Grid.fit(32n,height,common)}
  +packed_occ : U32 = U32{Grid.fit(32n,height,occupied)}
  +y = U32.is_zero(U32.and(packed_ones,bit))
  +z = U32.is_zero(U32.and(packed_zeros,bit))
  +c = U32.is_ne(U32.and(packed_common,bit),0)
  +o = U32.is_ne(U32.and(packed_occ,bit),0)
  +a = U32.is_ne(U32.shrn(packed_occ,1n+row),0)
  %Equal.sym(Bool,y,Bool.not(Cells.bit(height,ones,row)),absent(height,row,ones,inside)) :
    {Free.Row{_,z,c,o,a} == Laws.observed(height,row,ones,zeros,common,occupied) : Free.Row}
  %Equal.sym(Bool,z,Bool.not(Cells.bit(height,zeros,row)),absent(height,row,zeros,inside)) :
    {Free.Row{Bool.not(Cells.bit(height,ones,row)),_,c,o,a} == Laws.observed(height,row,ones,zeros,common,occupied) : Free.Row}
  %Equal.sym(Bool,c,Cells.bit(height,common,row),present(height,row,common,inside)) :
    {Free.Row{Bool.not(Cells.bit(height,ones,row)),Bool.not(Cells.bit(height,zeros,row)),_,o,a} ==
      Laws.observed(height,row,ones,zeros,common,occupied) : Free.Row}
  %Equal.sym(Bool,o,Cells.bit(height,occupied,row),present(height,row,occupied,inside)) :
    {Free.Row{Bool.not(Cells.bit(height,ones,row)),Bool.not(Cells.bit(height,zeros,row)),Cells.bit(height,common,row),_,a} ==
      Laws.observed(height,row,ones,zeros,common,occupied) : Free.Row}
  %Equal.sym(Bool,a,Bool.not(Laws.zero_after(height,occupied,1n+row)),above_packed(height,occupied,1n+row,fits)) :
    {Free.Row{Bool.not(Cells.bit(height,ones,row)),Bool.not(Cells.bit(height,zeros,row)),Cells.bit(height,common,row),Cells.bit(height,occupied,row),_} ==
      Laws.observed(height,row,ones,zeros,common,occupied) : Free.Row}
  {==}
