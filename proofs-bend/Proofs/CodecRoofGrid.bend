import Base
import ../Tetris/Cells.bend as Cells
import ./Arithmetic.bend as A
import ./FilterIndex.bend as Index
import ./WordEquality.bend as W
import ./CodecRoofGridLaws.bend as Laws

def zero_twice(lines: Nat) -> {Laws.transpose(lines,0n,Laws.empty_lines(lines)) == Unit{} : Unit}:
  match lines:
    case 0n: {==}
    case 1n++k:
      Equal.cong(Unit,Unit,cols => Laws.push(0n,k,WNil{},cols),Laws.transpose(k,0n,Laws.empty_lines(k)),Unit{},zero_twice(k))

def push_inverse(width: Nat,+height: Nat,+row: Word(width),+columns: Laws.Grid(width,height)) ->
  {Laws.transpose(width,1n+height,Laws.push(width,height,row,columns)) ==
    Laws.Line{row,Laws.transpose(width,height,columns)} : Laws.Grid(1n+height,width)}:
  match width row columns:
    case 0n WNil{} Unit{}: {==}
    case 1n++k WCon{+bit,+rest} Laws.Line{+column,+tail}:
      +a = Laws.transpose(k,1n+height,Laws.push(k,height,rest,tail))
      +b : Laws.Grid(1n+height,k) = Laws.Line{rest,Laws.transpose(k,height,tail)}
      Equal.cong(Laws.Grid(1n+height,k),Laws.Grid(1n+height,1n+k),
        inner => Laws.push(1n+height,k,WCon{bit,column},inner),a,b,push_inverse(k,height,rest,tail))

def Laws.codec_roof_grid_transpose_involution(lines,width,grid):
  match lines grid:
    case 0n Unit{}: zero_twice(width)
    case 1n++k Laws.Line{+row,+rest}:
      +columns = Laws.transpose(k,width,rest)
      +restored = Laws.transpose(width,k,columns)
      Equal.trans(Laws.Grid(1n+k,width),Laws.transpose(width,1n+k,Laws.push(width,k,row,columns)),Laws.Line{row,restored},Laws.Line{row,rest},
        push_inverse(width,k,row,columns),
        Equal.cong(Laws.Grid(k,width),Laws.Grid(1n+k,width),tail => Laws.Line{row,tail},restored,rest,
          Laws.codec_roof_grid_transpose_involution(k,width,rest)))

def empty_cell(lines: Nat,+line: Nat,+offset: Nat) ->
  {Laws.cell(lines,0n,Laws.empty_lines(lines),line,offset) == False{} : Bool}:
  match lines line:
    case 0n _: {==}
    case 1n+k 0n: {==}
    case 1n+k 1n+r: empty_cell(k,r,offset)

def push_new(width: Nat,+height: Nat,+row: Word(width),+columns: Laws.Grid(width,height),+c: Nat) ->
  {Laws.cell(width,1n+height,Laws.push(width,height,row,columns),c,0n) == Cells.bit(width,row,c) : Bool}:
  match width row columns c:
    case 0n WNil{} Unit{} _: {==}
    case 1n+k WCon{_,_} Laws.Line{_,_} 0n: {==}
    case 1n+k WCon{_,rest} Laws.Line{_,tail} 1n+r: push_new(k,height,rest,tail,r)

def push_old(width: Nat,+height: Nat,+row: Word(width),+columns: Laws.Grid(width,height),+c: Nat,+r: Nat) ->
  {Laws.cell(width,1n+height,Laws.push(width,height,row,columns),c,1n+r) == Laws.cell(width,height,columns,c,r) : Bool}:
  match width row columns c:
    case 0n WNil{} Unit{} _: {==}
    case 1n+k WCon{_,_} Laws.Line{_,_} 0n: {==}
    case 1n+k WCon{_,rest} Laws.Line{_,tail} 1n+j: push_old(k,height,rest,tail,j,r)

def Laws.codec_roof_grid_transpose_cell(lines,width,grid,r,c):
  match lines grid r:
    case 0n Unit{} _: empty_cell(width,c,r)
    case 1n+k Laws.Line{row,rest} 0n: push_new(width,k,row,Laws.transpose(k,width,rest),c)
    case 1n++k Laws.Line{+row,+rest} 1n++j:
      +columns = Laws.transpose(k,width,rest)
      Equal.trans(Bool,Laws.cell(width,1n+k,Laws.push(width,k,row,columns),c,1n+j),Laws.cell(width,k,columns,c,j),
        Laws.cell(k,width,rest,j,c),push_old(width,k,row,columns,c,j),
        Laws.codec_roof_grid_transpose_cell(k,width,rest,j,c))

def zero_cell(n: Nat,+offset: Nat) -> {Cells.bit(n,Word.zero(n),offset) == False{} : Bool}:
  match n offset:
    case 0n _: {==}
    case 1n+k 0n: {==}
    case 1n+k 1n+r: zero_cell(k,r)

def below_zero(offset: Nat,within: {Nat.is_lt(offset,0n) == True{} : Bool}) -> Empty:
  match offset:
    case 0n: A.false_true(within)
    case 1n+k: A.false_true(within)

def fit_cell(dst: Nat,src: Nat,+word: Word(src),+offset: Nat,within: {Nat.is_lt(offset,dst) == True{} : Bool}) ->
  {Cells.bit(dst,Laws.fit(dst,src,word),offset) == Cells.bit(src,word,offset) : Bool}:
  match dst src word offset:
    case 0n n w r:
      Empty.absurd({False{} == Cells.bit(n,w,r) : Bool},below_zero(r,within))
    case 1n++k 0n WNil{} r: zero_cell(1n+k,r)
    case 1n+k 1n+j WCon{_,_} 0n: {==}
    case 1n+k 1n+j WCon{_,rest} 1n+r: fit_cell(k,j,rest,r,within)

def count_fit(dst: Nat,src: Nat,+word: Word(src),room: {Nat.is_le(src,dst) == True{} : Bool}) ->
  {Cells.count(dst,Laws.fit(dst,src,word)) == Cells.count(src,word) : Nat}:
  match dst src word:
    case 0n 0n WNil{}: {==}
    case 0n 1n+k _:
      Empty.absurd({0n == Cells.count(1n+k,word) : Nat},A.false_true(room))
    case 1n+k 0n WNil{}: Index.count_zero(1n+k)
    case 1n+k 1n+j WCon{False{},rest}: count_fit(k,j,rest,room)
    case 1n++k 1n++j WCon{True{},+rest}:
      Equal.cong(Nat,Nat,n => 1n+n,Cells.count(k,Laws.fit(k,j,rest)),Cells.count(j,rest),count_fit(k,j,rest,room))

def pad_zeros(n: Nat) -> {Word.shr.pad(n,Word.zero(n)) == Word.zero(1n+n) : Word(1n+n)}:
  match n:
    case 0n: {==}
    case 1n++k: W.cons(1n+k,False{},Word.shr.pad(k,Word.zero(k)),Word.zero(1n+k),pad_zeros(k))

def fit_pad(dst: Nat,src: Nat,word: Word(src),fits: {Nat.is_le(src,dst) == True{} : Bool}) ->
  {Word.shr.pad(dst,Laws.fit(dst,src,word)) == Laws.fit(1n+dst,src,word) : Word(1n+dst)}:
  match dst src word:
    case 0n 0n WNil{}: {==}
    case 0n 1n+k _:
      Empty.absurd({WCon{False{},WNil{}} == Laws.fit(1n,1n+k,word) : Word(1n)},A.false_true(fits))
    case 1n+k 0n WNil{}: pad_zeros(1n+k)
    case 1n++k 1n++j WCon{+bit,+rest}:
      W.cons(1n+k,bit,Word.shr.pad(k,Laws.fit(k,j,rest)),Laws.fit(1n+k,j,rest),fit_pad(k,j,rest,fits))

def strip_fitted(+height: Nat,+bit: Bool,+tail: Word(height),fits: {Nat.is_le(height,31n) == True{} : Bool}) ->
  {U32.shr(U32{Laws.fit(32n,1n+height,WCon{bit,tail})}) == U32{Laws.fit(32n,height,tail)} : U32}:
  W.u32(Word.shr.pad(31n,Laws.fit(31n,height,tail)),Laws.fit(32n,height,tail),fit_pad(31n,height,tail,fits))

def lower_column_cell(+height: Nat,+columns: +List<U32>,+row: Nat,column: Nat,
  within: {Nat.is_lt(row,height) == True{} : Bool}) ->
  {Laws.cell(List.length(&2,U32,columns),height,Laws.low_columns(height,columns),column,row) == Laws.native_cell(columns,column,row) : Bool}:
  match columns column:
    case Nil{} _: {==}
    case Con{U32{bits},_} 0n: fit_cell(height,32n,bits,row,within)
    case Con{_,rest} 1n+k: lower_column_cell(height,rest,row,k,within)

def Laws.codec_roof_grid_native_row_cell(height,columns,row,column,within):
  +width = List.length(&2,U32,columns)
  +lower = Laws.low_columns(height,columns)
  Equal.trans(Bool,Laws.cell(height,width,Laws.physical_rows(height,columns),row,column),Laws.cell(width,height,lower,column,row),
    Laws.native_cell(columns,column,row),Laws.codec_roof_grid_transpose_cell(width,height,lower,column,row),
    lower_column_cell(height,columns,row,column,within))

def packed_cell(lines: Nat,+height: Nat,+columns: Laws.Grid(lines,height),+row: Nat,column: Nat,
  within: {Nat.is_lt(row,32n) == True{} : Bool}) ->
  {Laws.native_cell(Laws.native_columns(lines,height,columns),column,row) == Laws.cell(lines,height,columns,column,row) : Bool}:
  match lines columns column:
    case 0n Unit{} _: {==}
    case 1n+k Laws.Line{bits,_} 0n: fit_cell(32n,height,bits,row,within)
    case 1n+k Laws.Line{_,rest} 1n+c: packed_cell(k,height,rest,row,c,within)

def Laws.codec_roof_grid_reconstruct_cell(height,width,rows,row,column,within):
  +cols = Laws.transpose(height,width,rows)
  Equal.trans(Bool,Laws.native_cell(Laws.from_rows(height,width,rows),column,row),Laws.cell(width,height,cols,column,row),
    Laws.cell(height,width,rows,row,column),packed_cell(width,height,cols,row,column,within),
    Laws.codec_roof_grid_transpose_cell(height,width,rows,row,column))

def Laws.codec_roof_grid_native_lower_roundtrip(height,columns,row,column,in_band,in_word):
  +width = List.length(&2,U32,columns)
  +rows = Laws.physical_rows(height,columns)
  Equal.trans(Bool,Laws.native_cell(Laws.from_rows(height,width,rows),column,row),Laws.cell(height,width,rows,row,column),
    Laws.native_cell(columns,column,row),Laws.codec_roof_grid_reconstruct_cell(height,width,rows,row,column,in_word),
    Laws.codec_roof_grid_native_row_cell(height,columns,row,column,in_band))

def Laws.codec_roof_grid_fit_roundtrip(width,carrier,word,within):
  match width carrier word:
    case 0n _ WNil{}: {==}
    case 1n+k 0n w: Empty.absurd({Laws.fit(1n+k,0n,WNil{}) == w : Word(1n+k)},A.false_true(within))
    case 1n++k 1n++n WCon{+bit,+tail}:
      Equal.cong(Word(k),Word(1n+k),x => WCon{bit,x},Laws.fit(k,n,Laws.fit(n,k,tail)),tail,
        Laws.codec_roof_grid_fit_roundtrip(k,n,tail,within))
