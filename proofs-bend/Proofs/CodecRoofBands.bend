import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecPrefix.bend as WordPrefix
import ./Arithmetic.bend as A
import ./CodecRoofGrid.bend as GridProof
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofProfile.bend as Profile
import ./FilterIndex.bend as Index
import ./WordEquality.bend as WordEq
import ./CodecRoofBandsLaws.bend as Laws

def column_join_split(low: Nat,+high: Nat,+word: Word(Nat.add(low,high))) ->
  {WordPrefix.join(low,high,Grid.fit(low,Nat.add(low,high),word),Laws.drop(low,high,word)) ==
    word : Word(Nat.add(low,high))}:
  match low word:
    case 0n _: {==}
    case 1n++k WCon{+bit,+rest}:
      WordEq.cons(Nat.add(k,high),bit,
        WordPrefix.join(k,high,Grid.fit(k,Nat.add(k,high),rest),Laws.drop(k,high,rest)),rest,column_join_split(k,high,rest))

def column_low_join(low: Nat,+high: Nat,+lower: Word(low),+upper: Word(high)) ->
  {Grid.fit(low,Nat.add(low,high),WordPrefix.join(low,high,lower,upper)) == lower : Word(low)}:
  match low lower:
    case 0n WNil{}: {==}
    case 1n++k WCon{+bit,+rest}:
      WordEq.cons(k,bit,Grid.fit(k,Nat.add(k,high),WordPrefix.join(k,high,rest,upper)),rest,column_low_join(k,high,rest,upper))

def column_high_join(low: Nat,+high: Nat,+lower: Word(low),+upper: Word(high)) ->
  {Laws.drop(low,high,WordPrefix.join(low,high,lower,upper)) == upper : Word(high)}:
  match low lower:
    case 0n WNil{}: {==}
    case 1n+k WCon{_,rest}: column_high_join(k,high,rest,upper)

def line_equal(+count: Nat,+height: Nat,+a: Word(height),+b: Word(height),+x: Grid.Grid(count,height),+y: Grid.Grid(count,height),
  head: {a == b : Word(height)},tail: {x == y : Grid.Grid(count,height)}) ->
  {Grid.Line{a,x} == Grid.Line{b,y} : Grid.Grid(1n+count,height)}:
  -T = Grid.Grid(1n+count,height)
  Equal.trans(T,Grid.Line{a,x},Grid.Line{b,x},Grid.Line{b,y},
    Equal.cong(Word(height),T,bits => Grid.Line{bits,x},a,b,head),
    Equal.cong(Grid.Grid(count,height),T,rest => Grid.Line{b,rest},x,y,tail))

def zip_split(width: Nat,+low: Nat,+high: Nat,+board: Grid.Grid(width,Nat.add(low,high))) ->
  {Laws.zip_columns(width,low,high,Laws.lower_columns(width,low,high,board),Laws.upper_columns(width,low,high,board)) ==
    board : Grid.Grid(width,Nat.add(low,high))}:
  match width board:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+column,+rest}:
      line_equal(k,Nat.add(low,high),WordPrefix.join(low,high,Grid.fit(low,Nat.add(low,high),column),Laws.drop(low,high,column)),column,
        Laws.zip_columns(k,low,high,Laws.lower_columns(k,low,high,rest),Laws.upper_columns(k,low,high,rest)),rest,
        column_join_split(low,high,column),zip_split(k,low,high,rest))

def zip_lower(width: Nat,+low: Nat,+high: Nat,+lower: Grid.Grid(width,low),+upper: Grid.Grid(width,high)) ->
  {Laws.lower_columns(width,low,high,Laws.zip_columns(width,low,high,lower,upper)) == lower : Grid.Grid(width,low)}:
  match width lower upper:
    case 0n Unit{} Unit{}: {==}
    case 1n++k Grid.Line{+a,+rest} Grid.Line{+b,+more}:
      line_equal(k,low,Grid.fit(low,Nat.add(low,high),WordPrefix.join(low,high,a,b)),a,
        Laws.lower_columns(k,low,high,Laws.zip_columns(k,low,high,rest,more)),rest,
        column_low_join(low,high,a,b),zip_lower(k,low,high,rest,more))

def zip_upper(width: Nat,+low: Nat,+high: Nat,+lower: Grid.Grid(width,low),+upper: Grid.Grid(width,high)) ->
  {Laws.upper_columns(width,low,high,Laws.zip_columns(width,low,high,lower,upper)) == upper : Grid.Grid(width,high)}:
  match width lower upper:
    case 0n Unit{} Unit{}: {==}
    case 1n++k Grid.Line{+a,+rest} Grid.Line{+b,+more}:
      line_equal(k,high,Laws.drop(low,high,WordPrefix.join(low,high,a,b)),b,
        Laws.upper_columns(k,low,high,Laws.zip_columns(k,low,high,rest,more)),more,
        column_high_join(low,high,a,b),zip_upper(k,low,high,rest,more))

def Laws.codec_roof_bands_join_split(width,low,high,board):
  +lower = Laws.lower_columns(width,low,high,board)
  +upper = Laws.upper_columns(width,low,high,board)
  +round = Grid.transpose(low,width,Grid.transpose(width,low,lower))
  %Equal.sym(Grid.Grid(width,low),round,lower,Grid.codec_roof_grid_transpose_involution(width,low,lower)) :
    {Laws.zip_columns(width,low,high,_,upper) == board : Grid.Grid(width,Nat.add(low,high))}
  zip_split(width,low,high,board)

def Laws.codec_roof_bands_split_join(width,low,high,bands):
  match bands:
    case Laws.Bands{+lower,+upper}:
      +columns = Grid.transpose(low,width,lower)
      +board = Laws.zip_columns(width,low,high,columns,upper)
      +a = Laws.lower_columns(width,low,high,board)
      +b = Laws.upper_columns(width,low,high,board)
      +down = Grid.transpose(width,low,a)
      +round = Grid.transpose(width,low,columns)
      +exact = Equal.trans(Grid.Grid(low,width),down,round,lower,
        Equal.cong(Grid.Grid(width,low),Grid.Grid(low,width),Grid.transpose(width,low),a,columns,zip_lower(width,low,high,columns,upper)),
        Grid.codec_roof_grid_transpose_involution(low,width,lower))
      %Equal.sym(Grid.Grid(low,width),down,lower,exact) : {Laws.Bands{_,b} == Laws.Bands{lower,upper} : Laws.Bands<width,low,high>}
      Equal.cong(Grid.Grid(width,high),Laws.Bands<width,low,high>,top => Laws.Bands{lower,top},b,upper,zip_upper(width,low,high,columns,upper))

def outside(n: Nat,+word: Word(n),row: Nat,above: {Nat.is_le(n,row) == True{} : Bool}) ->
  {Cells.bit(n,word,row) == False{} : Bool}:
  match n word row:
    case 0n WNil{} _: {==}
    case 1n+k WCon{bit,_} 0n: Empty.absurd({bit == False{} : Bool},A.false_true(above))
    case 1n+k WCon{_,rest} 1n+r: outside(k,rest,r,above)

def packed_read(+n: Nat,+word: Word(n),+row: Nat,+fits: {Nat.is_le(n,32n) == True{} : Bool},side: A.RowCut(row,32n)) ->
  {Cells.cell(U32{Grid.fit(32n,n,word)},row) == Cells.bit(n,word,row) : Bool}:
  match side:
    case Inl{inside}: GridProof.fit_cell(32n,n,word,row,inside)
    case Inr{+beyond}:
      Equal.trans(Bool,Cells.cell(U32{Grid.fit(32n,n,word)},row),False{},Cells.bit(n,word,row),outside(32n,Grid.fit(32n,n,word),row,beyond),
        Equal.sym(Bool,Cells.bit(n,word,row),False{},outside(n,word,row,A.le_trans(n,32n,row,fits,beyond))))

def drop_read(low: Nat,+high: Nat,+word: Word(Nat.add(low,high)),+row: Nat) ->
  {Cells.bit(high,Laws.drop(low,high,word),row) == Cells.bit(Nat.add(low,high),word,Nat.add(low,row)) : Bool}:
  match low word:
    case 0n _: {==}
    case 1n+k WCon{_,rest}: drop_read(k,high,rest,row)

def shifted_cell(+low: Nat,+high: Nat,+word: Word(Nat.add(low,high)),+row: Nat,
  +fits: {Nat.is_le(Nat.add(low,high),32n) == True{} : Bool}) ->
  {Cells.cell(U32{Grid.fit(32n,high,Laws.drop(low,high,word))},row) ==
    Cells.cell(U32.shrn(U32{Grid.fit(32n,Nat.add(low,high),word)},low),row) : Bool}:
  +whole = Nat.add(low,high)
  +r = Nat.add(low,row)
  +index = Nat.add(row,low)
  +source : U32 = U32{Grid.fit(32n,whole,word)}
  +top = Laws.drop(low,high,word)
  +out : U32 = U32{Grid.fit(32n,high,top)}
  +in_word = Cells.bit(whole,word,r)
  +hi = A.le_trans(high,whole,32n,A.add_right(0n,low,high,A.zero_le(low)),fits)
  Equal.trans(Bool,Cells.cell(out,row),Cells.bit(high,top,row),Cells.cell(U32.shrn(source,low),row),packed_read(high,top,row,hi,A.cut(row,32n)),
    Equal.trans(Bool,Cells.bit(high,top,row),in_word,Cells.cell(U32.shrn(source,low),row),drop_read(low,high,word,row),
      Equal.trans(Bool,in_word,Cells.cell(source,r),Cells.cell(U32.shrn(source,low),row),
        Equal.sym(Bool,Cells.cell(source,r),in_word,packed_read(whole,word,r,fits,A.cut(r,32n))),
        Equal.trans(Bool,Cells.cell(source,r),Cells.cell(source,index),Cells.cell(U32.shrn(source,low),row),
          Equal.cong(Nat,Bool,at => Cells.cell(source,at),r,index,A.add_comm(low,row)),
          Equal.sym(Bool,Cells.cell(U32.shrn(source,low),row),Cells.cell(source,index),Index.shrn_cell_index(source,low,row))))))

def columns_equal(+a: U32,+b: U32,+x: +List<U32>,+y: +List<U32>,head: {a == b : U32},tail: {x == y : +List<U32>}) ->
  {Con{a,x} == Con{b,y} : +List<U32>}:
  Equal.trans(+List<U32>,Con{a,x},Con{b,x},Con{b,y},
    Equal.cong(U32,+List<U32>,word => Con{word,x},a,b,head),
    Equal.cong(+List<U32>,+List<U32>,rest => Con{b,rest},x,y,tail))

def Laws.codec_roof_bands_native_upper(width,low,high,board,inside):
  match width board:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+column,+rest}:
      +size = Nat.add(low,high)
      +high_word : U32 = U32{Grid.fit(32n,high,Laws.drop(low,high,column))}
      +shifted_word = U32.shrn(U32{Grid.fit(32n,size,column)},low)
      columns_equal(high_word,shifted_word,Grid.native_columns(k,high,Laws.upper_columns(k,low,high,rest)),
        Upper.shifted_layout(low,Grid.native_columns(k,size,rest)),
        Profile.equal_u32(high_word,shifted_word,+row => shifted_cell(low,high,column,row,inside)),
        Laws.codec_roof_bands_native_upper(k,low,high,rest,inside))

def native_lower(width: Nat,+low: Nat,+high: Nat,+board: Grid.Grid(width,Nat.add(low,high)),+row: Nat,column: Nat,
  +inside: {Nat.is_le(Nat.add(low,high),32n) == True{} : Bool},+below: {Nat.is_lt(row,low) == True{} : Bool}) ->
  {Grid.cell(width,low,Laws.lower_columns(width,low,high,board),column,row) ==
    Grid.native_cell(Grid.native_columns(width,Nat.add(low,high),board),column,row) : Bool}:
  match width board column:
    case 0n Unit{} _: {==}
    case 1n+k Grid.Line{+head,_} 0n:
      +n = Nat.add(low,high)
      Equal.trans(Bool,Cells.bit(low,Grid.fit(low,n,head),row),Cells.bit(n,head,row),Cells.cell(U32{Grid.fit(32n,n,head)},row),
        GridProof.fit_cell(low,n,head,row,below),Equal.sym(Bool,Cells.cell(U32{Grid.fit(32n,n,head)},row),Cells.bit(n,head,row),
          packed_read(n,head,row,inside,A.cut(row,32n))))
    case 1n+k Grid.Line{_,rest} 1n+c: native_lower(k,low,high,rest,row,c,inside,below)

def Laws.codec_roof_bands_native_lower_cell(width,low,high,board,row,column,inside,below):
  +lower = Laws.lower_columns(width,low,high,board)
  Equal.trans(Bool,Grid.cell(low,width,Grid.transpose(width,low,lower),row,column),Grid.cell(width,low,lower,column,row),
    Grid.native_cell(Grid.native_columns(width,Nat.add(low,high),board),column,row),
    Grid.codec_roof_grid_transpose_cell(width,low,lower,column,row),native_lower(width,low,high,board,row,column,inside,below))
