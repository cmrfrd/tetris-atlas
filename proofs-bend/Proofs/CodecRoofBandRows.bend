import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecPrefix.bend as WordPrefix
import ../Tetris/Solid.bend as Solid
import ./Arithmetic.bend as A
import ./CodecRoofBands.bend as BandProof
import ./CodecRoofBandsLaws.bend as Bands
import ./Equality.bend as Eq
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasks.bend as MaskProof
import ./CodecRoofRowMasksLaws.bend as Masks
import ./Solid.bend as SolidProof
import ./WordEquality.bend as WordEq
import ./CodecRoofBandRowsLaws.bend as Laws

def zero_word(n: Nat) -> {Solid.zero_bits(n,Word.zero(n)) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: zero_word(k)

def zero_pad(dst: Nat,src: Nat,+word: Word(src),within: {Nat.is_le(src,dst) == True{} : Bool}) ->
  {Solid.zero_bits(dst,Grid.fit(dst,src,word)) == Solid.zero_bits(src,word) : Bool}:
  match dst src word:
    case 0n 0n WNil{}: {==}
    case 0n 1n+k _:
      Empty.absurd({True{} == Solid.zero_bits(1n+k,word) : Bool},A.false_true(within))
    case 1n++k 0n WNil{}: zero_word(1n+k)
    case 1n+k 1n+j WCon{False{},tail}: zero_pad(k,j,tail,within)
    case 1n+k 1n+j WCon{True{},_}: {==}

def prefix_pad(dst: Nat,src: Nat,+word: Word(src),within: {Nat.is_le(src,dst) == True{} : Bool}) ->
  {Solid.prefix_bits(dst,Grid.fit(dst,src,word)) == Solid.prefix_bits(src,word) : Bool}:
  match dst src word:
    case 0n 0n WNil{}: {==}
    case 0n 1n+k _:
      Empty.absurd({True{} == Solid.prefix_bits(1n+k,word) : Bool},A.false_true(within))
    case 1n+k 0n WNil{}: zero_word(k)
    case 1n+k 1n+j WCon{False{},tail}: zero_pad(k,j,tail,within)
    case 1n+k 1n+j WCon{True{},tail}: prefix_pad(k,j,tail,within)

def uniform_zero(height: Nat,word: Word(height)) ->
  {Solid.zero_bits(height,word) == Laws.uniform(False{},height,word) : Bool}:
  match height word:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{},tail}: uniform_zero(k,tail)
    case 1n+k WCon{True{},_}: {==}

def occupied_nonzero(height: Nat,+word: Word(height),top: {Laws.last(height,word) == True{} : Bool}) ->
  {Solid.zero_bits(height,word) == False{} : Bool}:
  match height word:
    case 0n WNil{}: Empty.absurd({True{} == False{} : Bool},A.false_true(top))
    case 1n WCon{False{},WNil{}}: Empty.absurd({True{} == False{} : Bool},A.false_true(top))
    case 2n+k WCon{False{},tail}: occupied_nonzero(1n+k,tail,top)
    case 1n+k WCon{True{},_}: {==}

def prefix_top(height: Nat,+word: Word(height),top: {Laws.last(height,word) == True{} : Bool}) ->
  {Solid.prefix_bits(height,word) == Laws.uniform(True{},height,word) : Bool}:
  match height word:
    case 0n WNil{}: {==}
    case 1n WCon{False{},WNil{}}: Empty.absurd({True{} == False{} : Bool},A.false_true(top))
    case 1n WCon{True{},WNil{}}: {==}
    case 2n+k WCon{False{},tail}: occupied_nonzero(1n+k,tail,top)
    case 2n+k WCon{True{},tail}: prefix_top(1n+k,tail,top)

def and_cong(+a: Bool,+b: Bool,+x: Bool,+y: Bool,left: {a == x : Bool},right: {b == y : Bool}) ->
  {Bool.and(a,b) == Bool.and(x,y) : Bool}:
  Equal.trans(Bool,Bool.and(a,b),Bool.and(x,b),Bool.and(x,y),
    Equal.cong(Bool,Bool,v => Bool.and(v,b),a,x,left),
    Equal.cong(Bool,Bool,v => Bool.and(x,v),b,y,right))

def read_catalog(stats: Catalog.BoardStats) ->
  {Laws.catalog(stats) == Bool.and(U32.is_zero(Masks.native_read(True{},stats)),Solid.column_prefix(Masks.native_read(False{},stats))) : Bool}:
  match stats:
    case Catalog.Stats{_,_,_,_}: {==}

def native_zero(+n: Nat,+word: Word(n),within: {Nat.is_le(n,32n) == True{} : Bool}) ->
  {U32.is_zero(U32{Grid.fit(32n,n,word)}) == Laws.uniform(False{},n,word) : Bool}:
  +padded = Grid.fit(32n,n,word)
  Equal.trans(Bool,U32.is_zero(U32{padded}),Solid.zero_bits(32n,padded),Laws.uniform(False{},n,word),SolidProof.zero_exact(32n,padded),
    Equal.trans(Bool,Solid.zero_bits(32n,padded),Solid.zero_bits(n,word),Laws.uniform(False{},n,word),
      zero_pad(32n,n,word,within),uniform_zero(n,word)))

def native_prefix(+n: Nat,+word: Word(n),within: {Nat.is_le(n,32n) == True{} : Bool},top: {Laws.last(n,word) == True{} : Bool}) ->
  {Solid.column_prefix(U32{Grid.fit(32n,n,word)}) == Laws.uniform(True{},n,word) : Bool}:
  +padded = Grid.fit(32n,n,word)
  Equal.trans(Bool,Solid.column_prefix(U32{padded}),Solid.prefix_bits(n,word),Laws.uniform(True{},n,word),
    prefix_pad(32n,n,word,within),prefix_top(n,word,top))

def Laws.codec_roof_catalog_rows_exact(others,height,board,inside,top):
  +width : Nat = 1n+others
  +summary = Catalog.measure(Grid.native_columns(width,height,board))
  +full = Masks.mask(True{},width,height,board)
  +occupied = Masks.mask(False{},width,height,board)
  +all = Masks.native_read(True{},summary)
  +some = Masks.native_read(False{},summary)
  +full_native : U32 = U32{Grid.fit(32n,height,full)}
  +occupied_native : U32 = U32{Grid.fit(32n,height,occupied)}
  +no_full = Equal.trans(Bool,U32.is_zero(all),U32.is_zero(full_native),Laws.uniform(False{},height,full),
    Equal.cong(U32,Bool,U32.is_zero,all,full_native,Masks.codec_roof_catalog_row_mask(True{},others,height,board)),
    native_zero(height,full,inside))
  +no_empty = Equal.trans(Bool,Solid.column_prefix(some),Solid.column_prefix(occupied_native),Laws.uniform(True{},height,occupied),
    Equal.cong(U32,Bool,Solid.column_prefix,some,occupied_native,Masks.codec_roof_catalog_row_mask(False{},others,height,board)),
    native_prefix(height,occupied,inside,top))
  Equal.trans(Bool,Laws.catalog(summary),Bool.and(U32.is_zero(all),Solid.column_prefix(some)),Laws.columns(width,height,board),read_catalog(summary),
    and_cong(U32.is_zero(all),Solid.column_prefix(some),Laws.uniform(False{},height,full),Laws.uniform(True{},height,occupied),no_full,no_empty))

def fill_join(+all: Bool,low: Nat,+high: Nat) ->
  {Masks.fill(all,Nat.add(low,high)) == WordPrefix.join(low,high,Masks.fill(all,low),Masks.fill(all,high)) : Word(Nat.add(low,high))}:
  match all low:
    case True{} 0n: {==}
    case False{} 0n: {==}
    case +mode 1n++k:
      +height = Nat.add(k,high)
      +front = Masks.fill(mode,k)
      +top = Masks.fill(mode,high)
      +combined = WordPrefix.join(k,high,front,top)
      +expected = WordPrefix.join(1n+k,high,Masks.fill(mode,1n+k),top)
      Equal.trans(Word(1n+height),Masks.fill(mode,1n+height),WCon{mode,Masks.fill(mode,height)},expected,
        MaskProof.fill_cons(mode,height),Equal.trans(Word(1n+height),WCon{mode,Masks.fill(mode,height)},WCon{mode,combined},expected,
          WordEq.cons(height,mode,Masks.fill(mode,height),combined,fill_join(mode,k,high)),
          Equal.cong(Word(1n+k),Word(1n+height),part => WordPrefix.join(1n+k,high,part,top),WCon{mode,front},Masks.fill(mode,1n+k),
            Equal.sym(Word(1n+k),Masks.fill(mode,1n+k),WCon{mode,front},MaskProof.fill_cons(mode,k)))))

def merge_join(+mode: Bool,low: Nat,+high: Nat,+a: Word(low),+b: Word(high),+x: Word(low),+y: Word(high)) ->
  {Masks.merge(mode,Nat.add(low,high),WordPrefix.join(low,high,a,b),WordPrefix.join(low,high,x,y)) ==
    WordPrefix.join(low,high,Masks.merge(mode,low,a,x),Masks.merge(mode,high,b,y)) : Word(Nat.add(low,high))}:
  match mode low a x:
    case False{} 0n WNil{} WNil{}: {==}
    case True{} 0n WNil{} WNil{}: {==}
    case +all 1n++k WCon{+c,+tail} WCon{+d,+rest}:
      +height = Nat.add(k,high)
      +first = WordPrefix.join(k,high,tail,b)
      +second = WordPrefix.join(k,high,rest,y)
      +bit = Masks.combine(all,c,d)
      +lower = Masks.merge(all,k,tail,rest)
      +upper = Masks.merge(all,high,b,y)
      +combined = WordPrefix.join(k,high,lower,upper)
      +left = Masks.merge(all,1n+height,WCon{c,first},WCon{d,second})
      +right = WordPrefix.join(1n+k,high,Masks.merge(all,1n+k,WCon{c,tail},WCon{d,rest}),upper)
      Equal.trans(Word(1n+height),left,WCon{bit,Masks.merge(all,height,first,second)},right,
        MaskProof.cons_merge(all,height,c,d,first,second),
        Equal.trans(Word(1n+height),WCon{bit,Masks.merge(all,height,first,second)},WCon{bit,combined},right,
          WordEq.cons(height,bit,Masks.merge(all,height,first,second),combined,merge_join(all,k,high,tail,b,rest,y)),
          Equal.cong(Word(1n+k),Word(1n+height),part => WordPrefix.join(1n+k,high,part,upper),WCon{bit,lower},Masks.merge(all,1n+k,WCon{c,tail},WCon{d,rest}),
            Equal.sym(Word(1n+k),Masks.merge(all,1n+k,WCon{c,tail},WCon{d,rest}),WCon{bit,lower},MaskProof.cons_merge(all,k,c,d,tail,rest)))))

def zip_mask(+all: Bool,width: Nat,+low: Nat,+high: Nat,+bottom: Grid.Grid(width,low),+top: Grid.Grid(width,high)) ->
  {Masks.mask(all,width,Nat.add(low,high),Bands.zip_columns(width,low,high,bottom,top)) ==
    WordPrefix.join(low,high,Masks.mask(all,width,low,bottom),Masks.mask(all,width,high,top)) : Word(Nat.add(low,high))}:
  match width bottom top:
    case 0n Unit{} Unit{}: fill_join(all,low,high)
    case 1n++k Grid.Line{+x,+rest} Grid.Line{+y,+more}:
      +height = Nat.add(low,high)
      +head = WordPrefix.join(low,high,x,y)
      +a = Masks.mask(all,k,height,Bands.zip_columns(k,low,high,rest,more))
      +b = Masks.mask(all,k,low,rest)
      +c = Masks.mask(all,k,high,more)
      +joined = WordPrefix.join(low,high,b,c)
      Equal.trans(Word(height),Masks.merge(all,height,a,head),Masks.merge(all,height,joined,head),
        WordPrefix.join(low,high,Masks.merge(all,low,b,x),Masks.merge(all,high,c,y)),
        Equal.cong(Word(height),Word(height),part => Masks.merge(all,height,part,head),a,joined,zip_mask(all,k,low,high,rest,more)),
        merge_join(all,low,high,b,c,x,y))

def and_assoc(a: Bool,+b: Bool,+c: Bool) -> {Bool.and(Bool.and(a,b),c) == Bool.and(a,Bool.and(b,c)) : Bool}:
  match a:
    case False{}: {==}
    case True{}: {==}

def uniform_join(+wanted: Bool,low: Nat,+high: Nat,+bottom: Word(low),+top: Word(high)) ->
  {Laws.uniform(wanted,Nat.add(low,high),WordPrefix.join(low,high,bottom,top)) ==
    Bool.and(Laws.uniform(wanted,low,bottom),Laws.uniform(wanted,high,top)) : Bool}:
  match low bottom:
    case 0n WNil{}: {==}
    case 1n++k WCon{+bit,+rest}:
      +head = Laws.bit_matches(wanted,bit)
      +a = Laws.uniform(wanted,Nat.add(k,high),WordPrefix.join(k,high,rest,top))
      +b = Laws.uniform(wanted,k,rest)
      +c = Laws.uniform(wanted,high,top)
      Equal.trans(Bool,Bool.and(head,a),Bool.and(head,Bool.and(b,c)),Bool.and(Bool.and(head,b),c),
        Equal.cong(Bool,Bool,z => Bool.and(head,z),a,Bool.and(b,c),uniform_join(wanted,k,high,rest,top)),
        Equal.sym(Bool,Bool.and(Bool.and(head,b),c),Bool.and(head,Bool.and(b,c)),and_assoc(head,b,c)))

def uniform_zip(+wanted: Bool,+all: Bool,+width: Nat,+low: Nat,+high: Nat,+bottom: Grid.Grid(width,low),+top: Grid.Grid(width,high)) ->
  {Laws.uniform(wanted,Nat.add(low,high),Masks.mask(all,width,Nat.add(low,high),Bands.zip_columns(width,low,high,bottom,top))) ==
    Bool.and(Laws.uniform(wanted,low,Masks.mask(all,width,low,bottom)),Laws.uniform(wanted,high,Masks.mask(all,width,high,top))) : Bool}:
  +height = Nat.add(low,high)
  +whole = Masks.mask(all,width,height,Bands.zip_columns(width,low,high,bottom,top))
  +a = Masks.mask(all,width,low,bottom)
  +b = Masks.mask(all,width,high,top)
  +joined = WordPrefix.join(low,high,a,b)
  Equal.trans(Bool,Laws.uniform(wanted,height,whole),Laws.uniform(wanted,height,joined),Bool.and(Laws.uniform(wanted,low,a),Laws.uniform(wanted,high,b)),
    Equal.cong(Word(height),Bool,Laws.uniform(wanted,height),whole,joined,zip_mask(all,width,low,high,bottom,top)),
    uniform_join(wanted,low,high,a,b))

def cross(a: Bool,b: Bool,c: Bool,+d: Bool) -> {Bool.and(Bool.and(a,b),Bool.and(c,d)) == Bool.and(Bool.and(a,c),Bool.and(b,d)) : Bool}:
  match a b c:
    case False{} _ _: {==}
    case True{} False{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} True{} True{}: {==}

def zip_gate(+width: Nat,+low: Nat,+high: Nat,+bottom: Grid.Grid(width,low),+top: Grid.Grid(width,high)) ->
  {Laws.columns(width,Nat.add(low,high),Bands.zip_columns(width,low,high,bottom,top)) ==
    Bool.and(Laws.columns(width,low,bottom),Laws.columns(width,high,top)) : Bool}:
  +height = Nat.add(low,high)
  +full = Bands.zip_columns(width,low,high,bottom,top)
  +a = Laws.uniform(False{},low,Masks.mask(True{},width,low,bottom))
  +b = Laws.uniform(False{},high,Masks.mask(True{},width,high,top))
  +c = Laws.uniform(True{},low,Masks.mask(False{},width,low,bottom))
  +d = Laws.uniform(True{},high,Masks.mask(False{},width,high,top))
  Equal.trans(Bool,Laws.columns(width,height,full),Bool.and(Bool.and(a,b),Bool.and(c,d)),Bool.and(Laws.columns(width,low,bottom),Laws.columns(width,high,top)),
    and_cong(Laws.uniform(False{},height,Masks.mask(True{},width,height,full)),Laws.uniform(True{},height,Masks.mask(False{},width,height,full)),
      Bool.and(a,b),Bool.and(c,d),uniform_zip(False{},True{},width,low,high,bottom,top),uniform_zip(True{},False{},width,low,high,bottom,top)),
    cross(a,b,c,d))

def transpose_gate(+height: Nat,+width: Nat,+grid: Grid.Grid(height,width)) ->
  {Laws.columns(width,height,Grid.transpose(height,width,grid)) == Laws.rows(height,width,grid) : Bool}:
  +col = Grid.transpose(height,width,grid)
  +a = Masks.mask(True{},width,height,col)
  +b = Masks.mask(False{},width,height,col)
  +x = Masks.rows_mask(True{},height,width,grid)
  +y = Masks.rows_mask(False{},height,width,grid)
  Equal.trans(Bool,Laws.columns(width,height,col),Laws.paired(height,x,b),Laws.rows(height,width,grid),
    Equal.cong(Word(height),Bool,word => Laws.paired(height,word,b),a,x,MaskProof.row_mask_transpose(True{},height,width,grid)),
    Equal.cong(Word(height),Bool,Laws.paired(height,x),b,y,MaskProof.row_mask_transpose(False{},height,width,grid)))

def Laws.codec_roof_joined_rows_exact(width,low,high,bands):
  match bands:
    case Bands.Bands{+lower,+upper}:
      +bottom = Grid.transpose(low,width,lower)
      +full = Bands.zip_columns(width,low,high,bottom,upper)
      +lower_cols = Laws.columns(width,low,bottom)
      +lower_rows = Laws.rows(low,width,lower)
      +top = Laws.columns(width,high,upper)
      Equal.trans(Bool,Laws.columns(width,Nat.add(low,high),full),Bool.and(lower_cols,top),Bool.and(lower_rows,top),
        zip_gate(width,low,high,bottom,upper),
        Equal.cong(Bool,Bool,b => Bool.and(b,top),lower_cols,lower_rows,transpose_gate(low,width,lower)))

def structural_gate(+width: Nat,+cap: Nat,stats: Catalog.BoardStats) ->
  {Catalog.accepts_stats(width,cap,stats) == Bool.and(Laws.catalog(stats),Laws.budget(width,cap,stats)) : Bool}:
  match stats:
    case Catalog.Stats{+full,+occupied,+cells,+holes}:
      +pop = Nat.is_eq(Nat.mod(cells,Catalog.cell_modulus(Nat.mod(width,4n))),0n)
      Equal.sym(Bool,Bool.and(Bool.and(U32.is_zero(full),Solid.column_prefix(occupied)),Bool.and(Nat.is_le(holes,cap),pop)),
        Bool.and(U32.is_zero(full),Bool.and(Solid.column_prefix(occupied),Bool.and(Nat.is_le(holes,cap),pop))),
        and_assoc(U32.is_zero(full),Solid.column_prefix(occupied),Bool.and(Nat.is_le(holes,cap),pop)))

def Laws.codec_roof_joined_catalog_structural(others,low,high,cap,bands,inside,top):
  +width : Nat = 1n+others
  +height = Nat.add(low,high)
  +full = Bands.join(width,low,high,bands)
  +stats = Catalog.measure(Grid.native_columns(width,height,full))
  +gate = Laws.catalog(stats)
  +rules = Laws.columns(width,height,full)
  +bands_ok = Laws.band_rows(width,low,high,bands)
  +budget = Laws.budget(width,cap,stats)
  +structural = Equal.trans(Bool,gate,rules,bands_ok,Laws.codec_roof_catalog_rows_exact(others,height,full,inside,top),
    Laws.codec_roof_joined_rows_exact(width,low,high,bands))
  Equal.trans(Bool,Catalog.accepts_stats(width,cap,stats),Bool.and(gate,budget),Bool.and(bands_ok,budget),
    structural_gate(width,cap,stats),Equal.cong(Bool,Bool,b => Bool.and(b,budget),gate,bands_ok,structural))

def and_true(a: Bool) -> {Bool.and(a,True{}) == a : Bool}:
  match a:
    case False{}: {==}
    case True{}: {==}

def and_false(a: Bool) -> {Bool.and(a,False{}) == False{} : Bool}:
  match a:
    case False{}: {==}
    case True{}: {==}

def or_same(a: Bool,b: Bool) -> {Bool.or(a,b) == Bool.or(b,a) : Bool}:
  match a b:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def and_same(a: Bool,b: Bool) -> {Bool.and(a,b) == Bool.and(b,a) : Bool}:
  match a b:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def word_area(width: Nat,word: Word(width)) -> {Nat.is_le(Cells.count(width,word),width) == True{} : Bool}:
  match width word:
    case 0n WNil{}: {==}
    case 1n++k WCon{False{},+rest}: A.le_step(Cells.count(k,rest),k,word_area(k,rest))
    case 1n+k WCon{True{},rest}: word_area(k,rest)

def row_nonempty(width: Nat,word: Word(width)) ->
  {Masks.reduce(False{},width,word) == Nat.is_lt(0n,Cells.count(width,word)) : Bool}:
  match width word:
    case 0n WNil{}: {==}
    case 1n++k WCon{False{},+rest}:
      +r = Masks.reduce(False{},k,rest)
      Equal.trans(Bool,Bool.or(r,False{}),r,Nat.is_lt(0n,Cells.count(k,rest)),or_same(r,False{}),row_nonempty(k,rest))
    case 1n+k WCon{True{},rest}: or_same(Masks.reduce(False{},k,rest),True{})

def row_not_full(width: Nat,word: Word(width)) ->
  {Bool.not(Masks.reduce(True{},width,word)) == Nat.is_lt(Cells.count(width,word),width) : Bool}:
  match width word:
    case 0n WNil{}: {==}
    case 1n++k WCon{False{},+rest}:
      +r = Masks.reduce(True{},k,rest)
      +test = Nat.is_lt(Cells.count(k,rest),1n+k)
      Equal.trans(Bool,Bool.not(Bool.and(r,False{})),True{},test,
        Equal.cong(Bool,Bool,Bool.not,Bool.and(r,False{}),False{},and_false(r)),
        Equal.sym(Bool,test,True{},A.le_lt(Cells.count(k,rest),k,word_area(k,rest))))
    case 1n++k WCon{True{},+rest}:
      +r = Masks.reduce(True{},k,rest)
      Equal.trans(Bool,Bool.not(Bool.and(r,True{})),Bool.not(r),Nat.is_lt(Cells.count(k,rest),k),
        Equal.cong(Bool,Bool,Bool.not,Bool.and(r,True{}),r,and_true(r)),row_not_full(k,rest))

def wanted_bit(wanted: Bool,actual: Bool) -> {Laws.bit_matches(wanted,actual) == Bool.pick(Bool,wanted,actual,Bool.not(actual)) : Bool}:
  match wanted actual:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def row_admit(+width: Nat,+row: Word(width)) ->
  {Bool.and(Laws.bit_matches(False{},Masks.reduce(True{},width,row)),Laws.bit_matches(True{},Masks.reduce(False{},width,row))) ==
    Bool.and(Nat.is_lt(0n,Cells.count(width,row)),Nat.is_lt(Cells.count(width,row),width)) : Bool}:
  +full = Masks.reduce(True{},width,row)
  +occupied = Masks.reduce(False{},width,row)
  +a = Laws.bit_matches(False{},full)
  +b = Laws.bit_matches(True{},occupied)
  +count = Cells.count(width,row)
  +some = Nat.is_lt(0n,count)
  +room = Nat.is_lt(count,width)
  +checked_room = Equal.trans(Bool,a,Bool.not(full),room,wanted_bit(False{},full),row_not_full(width,row))
  +checked_some = Equal.trans(Bool,b,occupied,some,wanted_bit(True{},occupied),row_nonempty(width,row))
  Equal.trans(Bool,Bool.and(a,b),Bool.and(room,some),Bool.and(some,room),
    and_cong(a,b,room,some,checked_room,checked_some),and_same(room,some))

def Laws.codec_roof_rows_population_gate(height,width,grid):
  match height grid:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+head,+rest}:
      +full = Laws.bit_matches(False{},Masks.reduce(True{},width,head))
      +occupied = Laws.bit_matches(True{},Masks.reduce(False{},width,head))
      +a = Laws.uniform(False{},k,Masks.rows_mask(True{},k,width,rest))
      +b = Laws.uniform(True{},k,Masks.rows_mask(False{},k,width,rest))
      +cells = Cells.count(width,head)
      +proper = Bool.and(Nat.is_lt(0n,cells),Nat.is_lt(cells,width))
      Equal.trans(Bool,Bool.and(Bool.and(full,a),Bool.and(occupied,b)),Bool.and(Bool.and(full,occupied),Bool.and(a,b)),
        Bool.and(proper,Laws.proper_rows(k,width,rest)),cross(full,a,occupied,b),
        and_cong(Bool.and(full,occupied),Bool.and(a,b),proper,Laws.proper_rows(k,width,rest),row_admit(width,head),
          Laws.codec_roof_rows_population_gate(k,width,rest)))

def packed_ones(dst: Nat,src: Nat,+word: Word(src),within: {Nat.is_le(src,dst) == True{} : Bool}) ->
  {Cmp.is_eq(Word.cmp(dst,Grid.fit(dst,src,word),Grid.fit(dst,src,Masks.fill(True{},src)))) ==
    Laws.uniform(True{},src,word) : Bool}:
  match dst src word:
    case 0n 0n WNil{}: {==}
    case 0n 1n+k _:
      Empty.absurd({True{} == Laws.uniform(True{},1n+k,word) : Bool},A.false_true(within))
    case 1n++k 0n WNil{}: Eq.word_refl(1n+k,Word.zero(1n+k))
    case 1n++k 1n++j WCon{False{},rest}:
      Eq.cmp_different_heads(False{},Word.cmp(k,Grid.fit(k,j,rest),Grid.fit(k,j,Masks.fill(True{},j))))
    case 1n++k 1n++j WCon{True{},+rest}:
      +tail = Word.cmp(k,Grid.fit(k,j,rest),Grid.fit(k,j,Masks.fill(True{},j)))
      Equal.trans(Bool,Cmp.is_eq(Word.cmp.fin(True{},True{},tail)),Cmp.is_eq(tail),Laws.uniform(True{},j,rest),
        Eq.cmp_equal_heads(True{},tail),packed_ones(k,j,rest,within))

def Laws.codec_roof_eight_row_mask_gate(others,upper):
  +width : Nat = 1n+others
  +summary = Catalog.measure(Grid.native_columns(width,8n,upper))
  +full = Masks.mask(True{},width,8n,upper)
  +occupied = Masks.mask(False{},width,8n,upper)
  +all = Masks.native_read(True{},summary)
  +some = Masks.native_read(False{},summary)
  +raw_full : U32 = U32{Grid.fit(32n,8n,full)}
  +raw_occupied : U32 = U32{Grid.fit(32n,8n,occupied)}
  +a = Equal.trans(Bool,U32.is_zero(all),U32.is_zero(raw_full),Laws.uniform(False{},8n,full),
    Equal.cong(U32,Bool,U32.is_zero,all,raw_full,Masks.codec_roof_catalog_row_mask(True{},others,8n,upper)),
    native_zero(8n,full,{==}))
  +b = Equal.trans(Bool,U32.is_eq(some,255),U32.is_eq(raw_occupied,255),Laws.uniform(True{},8n,occupied),
    Equal.cong(U32,Bool,x => U32.is_eq(x,255),some,raw_occupied,Masks.codec_roof_catalog_row_mask(False{},others,8n,upper)),
    packed_ones(32n,8n,occupied,{==}))
  and_cong(U32.is_zero(all),U32.is_eq(some,255),Laws.uniform(False{},8n,full),Laws.uniform(True{},8n,occupied),a,b)

def Laws.codec_roof_standard_catalog_band_gates(cap,lower,upper,top):
  +pair : Bands.Bands<10n,12n,8n> = Bands.Bands{lower,upper}
  +combined = Bands.join(10n,12n,8n,pair)
  +summary = Catalog.measure(Grid.native_columns(10n,20n,combined))
  +upper_summary = Catalog.measure(Grid.native_columns(10n,8n,upper))
  +before = Laws.band_rows(10n,12n,8n,pair)
  +after = Bool.and(Laws.proper_rows(12n,10n,lower),Laws.upper_gate(upper_summary))
  +exact = and_cong(Laws.rows(12n,10n,lower),Laws.columns(10n,8n,upper),Laws.proper_rows(12n,10n,lower),Laws.upper_gate(upper_summary),
    Laws.codec_roof_rows_population_gate(12n,10n,lower),
    Equal.sym(Bool,Laws.upper_gate(upper_summary),Laws.columns(10n,8n,upper),Laws.codec_roof_eight_row_mask_gate(9n,upper)))
  +budget = Laws.budget(10n,cap,summary)
  Equal.trans(Bool,Catalog.accepts_stats(10n,cap,summary),Bool.and(before,budget),Bool.and(after,budget),
    Laws.codec_roof_joined_catalog_structural(9n,12n,8n,cap,pair,{==},top),
    Equal.cong(Bool,Bool,rows => Bool.and(rows,budget),before,after,exact))
