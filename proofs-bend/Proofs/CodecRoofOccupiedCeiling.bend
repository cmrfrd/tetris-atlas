import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoof.bend as Roof
import ./Arithmetic.bend as A
import ./CodecRoofBandRows.bend as RowsProof
import ./CodecRoofBandRowsLaws.bend as Rows
import ./CodecRoofGrid.bend as GridProof
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofOccupiedCeilingLaws.bend as Laws
import ./CodecRoofRowMasksLaws.bend as Masks
import ./Equality.bend as Eq

def any(bits: +List<Bool>) -> Bool:
  match bits:
    case Nil{}: False{}
    case Con{head,tail}: Bool.or(head,any(tail))

def nonempty_row(bits: +List<Bool>,known: {Bool.not(Cells.row_at_most_one_run(bits)) == True{} : Bool}) ->
  {any(bits) == True{} : Bool}:
  match bits:
    case Nil{}: known
    case Con{False{},rest}: nonempty_row(rest,known)
    case Con{True{},_}: {==}

def zero_last(depth: Nat) -> {Rows.last(1n+depth,Word.zero(1n+depth)) == False{} : Bool}:
  match depth:
    case 0n: {==}
    case 1n+k: zero_last(k)

def last_at(depth: Nat,word: Word(1n+depth)) ->
  {Rows.last(1n+depth,word) == Cells.bit(1n+depth,word,depth) : Bool}:
  match depth word:
    case 0n WCon{_,WNil{}}: {==}
    case 1n+k WCon{_,tail}: last_at(k,tail)

def last_or(depth: Nat,left: Word(1n+depth),right: Word(1n+depth)) ->
  {Rows.last(1n+depth,Word.or(1n+depth,left,right)) ==
    Bool.or(Rows.last(1n+depth,left),Rows.last(1n+depth,right)) : Bool}:
  match depth left right:
    case 0n WCon{_,WNil{}} WCon{_,WNil{}}: {==}
    case 1n+k WCon{_,a} WCon{_,b}: last_or(k,a,b)

def or_swap(a: Bool,b: Bool) -> {Bool.or(a,b) == Bool.or(b,a) : Bool}:
  match a b:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def observe(+depth: Nat,+column: Word(1n+depth),within: {Nat.is_lt(depth,32n) == True{} : Bool}) ->
  {Rows.last(1n+depth,column) == Cells.cell(U32{Grid.fit(32n,1n+depth,column)},depth) : Bool}:
  +low = Cells.bit(1n+depth,column,depth)
  +native = Cells.cell(U32{Grid.fit(32n,1n+depth,column)},depth)
  Equal.trans(Bool,Rows.last(1n+depth,column),low,native,last_at(depth,column),
    Equal.sym(Bool,native,low,GridProof.fit_cell(32n,1n+depth,column,depth,within)))

def masked_top(width: Nat,+depth: Nat,board: Grid.Grid(width,1n+depth),+within: {Nat.is_lt(depth,32n) == True{} : Bool}) ->
  {Rows.last(1n+depth,Masks.mask(False{},width,1n+depth,board)) ==
    any(Cells.row_bits(Grid.native_columns(width,1n+depth,board),depth)) : Bool}:
  match width board:
    case 0n Unit{}: zero_last(depth)
    case 1n++k Grid.Line{+word,+tail}:
      +height : Nat = 1n+depth
      +col = Rows.last(height,word)
      +rest = Masks.mask(False{},k,height,tail)
      +a = Rows.last(height,rest)
      +b = any(Cells.row_bits(Grid.native_columns(k,height,tail),depth))
      +core = Cells.cell(U32{Grid.fit(32n,height,word)},depth)
      +start = Rows.last(height,Word.or(height,rest,word))
      +end = Bool.or(core,b)
      Equal.trans(Bool,start,Bool.or(a,col),end,last_or(depth,rest,word),
        Equal.trans(Bool,Bool.or(a,col),Bool.or(col,a),end,or_swap(a,col),
          Equal.trans(Bool,Bool.or(col,a),Bool.or(core,a),end,
            Equal.cong(Bool,Bool,v => Bool.or(v,a),col,core,observe(depth,word,within)),
            Equal.cong(Bool,Bool,v => Bool.or(core,v),a,b,masked_top(k,depth,tail,within)))))

def Laws.codec_roof_excluded_ceiling_occupied(grid,board,columns,excluded):
  +row = Cells.row_observation(board,19n)
  +native = Cells.row_bits(Grid.native_columns(10n,20n,grid),19n)
  +gap = Eq.and_left(Roof.gapped(board),Bool.not(Roof.possible(board)),excluded)
  +top = Rows.last(20n,Masks.mask(False{},10n,20n,grid))
  Equal.trans(Bool,top,any(native),True{},masked_top(10n,19n,grid,{==}),
    Equal.trans(Bool,any(native),any(row),True{},
      Equal.cong(+List<U32>,Bool,vs => any(Cells.row_bits(vs,19n)),Grid.native_columns(10n,20n,grid),Cells.columns(board),
        Equal.sym(+List<U32>,Cells.columns(board),Grid.native_columns(10n,20n,grid),columns)),
      nonempty_row(row,gap)))
