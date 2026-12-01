import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ./CodecRoofGrid.bend as GridProof
import ./CodecRoofGridLaws.bend as Grid
import ./WordEquality.bend as WordEq
import ./CodecRoofRowMasksLaws.bend as Laws

def cons_merge(all: Bool,+n: Nat,+a: Bool,+b: Bool,+left: Word(n),+right: Word(n)) ->
  {Laws.merge(all,1n+n,WCon{a,left},WCon{b,right}) ==
    WCon{Laws.combine(all,a,b),Laws.merge(all,n,left,right)} : Word(1n+n)}:
  match all:
    case False{}: {==}
    case True{}: {==}

def fill_cons(all: Bool,+n: Nat) ->
  {Laws.fill(all,1n+n) == WCon{all,Laws.fill(all,n)} : Word(1n+n)}:
  match all:
    case False{}: {==}
    case True{}: {==}

def identity(all: Bool,bit: Bool) -> {Laws.combine(all,all,bit) == bit : Bool}:
  match all:
    case False{}: {==}
    case True{}: {==}

def merge_identity(+all: Bool,n: Nat,word: Word(n)) -> {Laws.merge(all,n,Laws.fill(all,n),word) == word : Word(n)}:
  match all n word:
    case False{} 0n WNil{}: {==}
    case True{} 0n WNil{}: {==}
    case +mode 1n++k WCon{+bit,+rest}:
      +seed = Laws.fill(mode,k)
      +next = Laws.merge(mode,k,seed,rest)
      Equal.trans(Word(1n+k),Laws.merge(mode,1n+k,Laws.fill(mode,1n+k),WCon{bit,rest}),
        Laws.merge(mode,1n+k,WCon{mode,seed},WCon{bit,rest}),WCon{bit,rest},
        Equal.cong(Word(1n+k),Word(1n+k),left => Laws.merge(mode,1n+k,left,WCon{bit,rest}),
          Laws.fill(mode,1n+k),WCon{mode,seed},fill_cons(mode,k)),
        Equal.trans(Word(1n+k),Laws.merge(mode,1n+k,WCon{mode,seed},WCon{bit,rest}),WCon{Laws.combine(mode,mode,bit),next},WCon{bit,rest},
          cons_merge(mode,k,mode,bit,seed,rest),
          Equal.trans(Word(1n+k),WCon{Laws.combine(mode,mode,bit),next},WCon{bit,next},WCon{bit,rest},
            Equal.cong(Bool,Word(1n+k),v => WCon{v,next},Laws.combine(mode,mode,bit),bit,identity(mode,bit)),
            WordEq.cons(k,bit,next,rest,merge_identity(mode,k,rest)))))

def zero_head(all: Bool,+n: Nat,same: {Laws.merge(all,n,Word.zero(n),Word.zero(n)) == Word.zero(n) : Word(n)}) ->
  {WCon{Laws.combine(all,False{},False{}),Laws.merge(all,n,Word.zero(n),Word.zero(n))} == Word.zero(1n+n) : Word(1n+n)}:
  match all:
    case False{}: WordEq.cons(n,False{},Word.or(n,Word.zero(n),Word.zero(n)),Word.zero(n),same)
    case True{}: WordEq.cons(n,False{},Word.and(n,Word.zero(n),Word.zero(n)),Word.zero(n),same)

def zero_merge(+all: Bool,n: Nat) -> {Laws.merge(all,n,Word.zero(n),Word.zero(n)) == Word.zero(n) : Word(n)}:
  match all n:
    case True{} 0n: {==}
    case False{} 0n: {==}
    case +mode 1n++k:
      mark = Laws.combine(mode,False{},False{})
      Equal.trans(Word(1n+k),Laws.merge(mode,1n+k,Word.zero(1n+k),Word.zero(1n+k)),
        WCon{mark,Laws.merge(mode,k,Word.zero(k),Word.zero(k))},Word.zero(1n+k),
        cons_merge(mode,k,False{},False{},Word.zero(k),Word.zero(k)),
        zero_head(mode,k,zero_merge(mode,k)))

def fit_merge(+all: Bool,dst: Nat,src: Nat,+a: Word(src),+b: Word(src)) ->
  {Laws.merge(all,dst,Grid.fit(dst,src,a),Grid.fit(dst,src,b)) ==
    Grid.fit(dst,src,Laws.merge(all,src,a,b)) : Word(dst)}:
  match all dst src a b:
    case +mode 0n _ _ _: zero_merge(mode,0n)
    case False{} 1n++k 0n WNil{} WNil{}: zero_merge(False{},1n+k)
    case True{} 1n++k 0n WNil{} WNil{}: zero_merge(True{},1n+k)
    case +mode 1n++k 1n++j WCon{+x,+p} WCon{+y,+q}:
      +bit = Laws.combine(mode,x,y)
      +formed = Laws.merge(mode,k,Grid.fit(k,j,p),Grid.fit(k,j,q))
      +tail = Grid.fit(k,j,Laws.merge(mode,j,p,q))
      +merged = Laws.merge(mode,1n+j,WCon{x,p},WCon{y,q})
      Equal.trans(Word(1n+k),Laws.merge(mode,1n+k,WCon{x,Grid.fit(k,j,p)},WCon{y,Grid.fit(k,j,q)}),WCon{bit,formed},Grid.fit(1n+k,1n+j,merged),
        cons_merge(mode,k,x,y,Grid.fit(k,j,p),Grid.fit(k,j,q)),
        Equal.trans(Word(1n+k),WCon{bit,formed},WCon{bit,tail},Grid.fit(1n+k,1n+j,merged),
          WordEq.cons(k,bit,formed,tail,fit_merge(mode,k,j,p,q)),
          Equal.sym(Word(1n+k),Grid.fit(1n+k,1n+j,merged),WCon{bit,tail},
            Equal.cong(Word(1n+j),Word(1n+k),word => Grid.fit(1n+k,1n+j,word),
              merged,WCon{bit,Laws.merge(mode,j,p,q)},cons_merge(mode,j,x,y,p,q)))))

def packed_merge(+all: Bool,left: U32,right: U32) -> U32:
  U32{a} = left
  U32{b} = right
  U32{Laws.merge(all,32n,a,b)}

def read_add(all: Bool,+column: U32,stats: Catalog.BoardStats) ->
  {Laws.native_read(all,Catalog.add_column(column,Cells.column_count(column),stats)) ==
    packed_merge(all,Laws.native_read(all,stats),column) : U32}:
  match all column stats:
    case False{} U32{_} Catalog.Stats{_,U32{_},_,_}: {==}
    case True{} U32{_} Catalog.Stats{U32{_},_,_,_}: {==}

def read_empty(all: Bool) -> {Laws.native_read(all,Catalog.measure([])) == U32{Laws.fill(all,32n)} : U32}:
  match all:
    case False{}: {==}
    case True{}: {==}

def native_merge(+all: Bool,+height: Nat,+head: Word(height),+rest: Word(height),+summary: Catalog.BoardStats,
  same: {Laws.native_read(all,summary) == U32{Grid.fit(32n,height,rest)} : U32}) ->
  {Laws.native_read(all,Catalog.add_column(U32{Grid.fit(32n,height,head)},Cells.count(32n,Grid.fit(32n,height,head)),summary)) ==
    U32{Grid.fit(32n,height,Laws.merge(all,height,rest,head))} : U32}:
  +incoming : U32 = U32{Grid.fit(32n,height,head)}
  +old = Laws.native_read(all,summary)
  +new : U32 = U32{Grid.fit(32n,height,rest)}
  Equal.trans(U32,Laws.native_read(all,Catalog.add_column(incoming,Cells.column_count(incoming),summary)),packed_merge(all,old,incoming),
    U32{Grid.fit(32n,height,Laws.merge(all,height,rest,head))},read_add(all,incoming,summary),
    Equal.trans(U32,packed_merge(all,old,incoming),packed_merge(all,new,incoming),U32{Grid.fit(32n,height,Laws.merge(all,height,rest,head))},
      Equal.cong(U32,U32,x => packed_merge(all,x,incoming),old,new,same),
      WordEq.u32(Laws.merge(all,32n,Grid.fit(32n,height,rest),Grid.fit(32n,height,head)),
        Grid.fit(32n,height,Laws.merge(all,height,rest,head)),fit_merge(all,32n,height,rest,head))))

def first_column(+all: Bool,+height: Nat,+head: Word(height)) ->
  {Laws.native_read(all,Catalog.measure(Grid.native_columns(1n,height,Grid.Line{head,Unit{}}))) ==
    U32{Grid.fit(32n,height,Laws.mask(all,1n,height,Grid.Line{head,Unit{}}))} : U32}:
  +start = Catalog.measure([])
  +incoming : U32 = U32{Grid.fit(32n,height,head)}
  +old = Laws.native_read(all,start)
  +seed : U32 = U32{Laws.fill(all,32n)}
  +reduced = Laws.merge(all,height,Laws.fill(all,height),head)
  +expected : U32 = U32{Grid.fit(32n,height,reduced)}
  +packed = Grid.fit(32n,height,head)
  +start_word = Laws.merge(all,32n,Laws.fill(all,32n),packed)
  +from_seed = WordEq.u32(start_word,packed,merge_identity(all,32n,packed))
  +to_expected = Equal.cong(Word(height),U32,word => U32{Grid.fit(32n,height,word)},head,reduced,
    Equal.sym(Word(height),reduced,head,merge_identity(all,height,head)))
  +started = Equal.cong(U32,U32,x => packed_merge(all,x,incoming),old,seed,read_empty(all))
  Equal.trans(U32,Laws.native_read(all,Catalog.add_column(incoming,Cells.column_count(incoming),start)),packed_merge(all,old,incoming),expected,
    read_add(all,incoming,start),Equal.trans(U32,packed_merge(all,old,incoming),packed_merge(all,seed,incoming),expected,started,
      Equal.trans(U32,packed_merge(all,seed,incoming),incoming,expected,from_seed,to_expected)))

def Laws.codec_roof_catalog_row_mask(all,others,height,grid):
  match others grid:
    case 0n Grid.Line{head,Unit{}}: first_column(all,height,head)
    case 1n++k Grid.Line{+head,+rest}:
      native_merge(all,height,head,Laws.mask(all,1n+k,height,rest),Catalog.measure(Grid.native_columns(1n+k,height,rest)),
        Laws.codec_roof_catalog_row_mask(all,k,height,rest))

def push_mask(+all: Bool,width: Nat,+height: Nat,+row: Word(width),+columns: Grid.Grid(width,height)) ->
  {Laws.mask(all,width,1n+height,Grid.push(width,height,row,columns)) ==
    WCon{Laws.reduce(all,width,row),Laws.mask(all,width,height,columns)} : Word(1n+height)}:
  match width row columns:
    case 0n WNil{} Unit{}: fill_cons(all,height)
    case 1n++k WCon{+bit,+rest} Grid.Line{+head,+tail}:
      +row_bit = Laws.reduce(all,k,rest)
      +next = Laws.mask(all,k,height,tail)
      +below = Laws.mask(all,k,1n+height,Grid.push(k,height,rest,tail))
      +lifted : Word(1n+height) = WCon{bit,head}
      Equal.trans(Word(1n+height),Laws.merge(all,1n+height,below,lifted),
        Laws.merge(all,1n+height,WCon{row_bit,next},lifted),WCon{Laws.combine(all,row_bit,bit),Laws.merge(all,height,next,head)},
        Equal.cong(Word(1n+height),Word(1n+height),value => Laws.merge(all,1n+height,value,lifted),below,WCon{row_bit,next},push_mask(all,k,height,rest,tail)),
        cons_merge(all,height,row_bit,bit,next,head))

def empty_mask(all: Bool,width: Nat) -> {Laws.mask(all,width,0n,Grid.empty_lines(width)) == WNil{} : Word(0n)}:
  match all width:
    case False{} 0n: {==}
    case True{} 0n: {==}
    case False{} 1n+k: {==}
    case True{} 1n+k: {==}

def row_mask_transpose(+all: Bool,rows: Nat,+width: Nat,+grid: Grid.Grid(rows,width)) ->
  {Laws.mask(all,width,rows,Grid.transpose(rows,width,grid)) == Laws.rows_mask(all,rows,width,grid) : Word(rows)}:
  match rows grid:
    case 0n Unit{}: empty_mask(all,width)
    case 1n++k Grid.Line{+row,+rest}:
      +columns = Grid.transpose(k,width,rest)
      +bit = Laws.reduce(all,width,row)
      +tail = Laws.mask(all,width,k,columns)
      Equal.trans(Word(1n+k),Laws.mask(all,width,1n+k,Grid.push(width,k,row,columns)),WCon{bit,tail},
        WCon{bit,Laws.rows_mask(all,k,width,rest)},push_mask(all,width,k,row,columns),
        WordEq.cons(k,bit,tail,Laws.rows_mask(all,k,width,rest),row_mask_transpose(all,k,width,rest)))

def Laws.codec_roof_transposed_row_mask(all,width,height,grid):
  # Induct on the row grid obtained by transposition, then use its inverse.
  +rows = Grid.transpose(width,height,grid)
  +restored = Grid.transpose(height,width,rows)
  Equal.trans(Word(height),Laws.mask(all,width,height,grid),Laws.mask(all,width,height,restored),Laws.rows_mask(all,height,width,rows),
    Equal.cong(Grid.Grid(width,height),Word(height),Laws.mask(all,width,height),grid,restored,
      Equal.sym(Grid.Grid(width,height),restored,grid,Grid.codec_roof_grid_transpose_involution(width,height,grid))),
    row_mask_transpose(all,height,width,rows))
