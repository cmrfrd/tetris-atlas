import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecMaskLayoutLaws.bend as Layout
import ./Bits.bend as Bit
import ./CodecRoofPrefix.bend as Marker
import ./OccupancyDrop.bend as Occupancy
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecResidualCatalog.bend as CatalogProof
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasks.bend as MaskProof
import ./CodecRoofRowMasksLaws.bend as Masks
import ./CodecRoofWord.bend as WordProof
import ./CodecRoofWordLaws.bend as Word
import ./CodecRowSweepRowMasks.bend as DecoderProof
import ./CodecRowSweepRowMasksLaws.bend as Decoder
import ./CodecRowSweepRowPlane.bend as PlaneProof
import ./CodecRowSweepRowPlaneLaws.bend as Plane
import ./Collapse.bend as Collapse
import ./Reflection.bend as Reflect
import ./WordEquality.bend as W
import ./CodecRowSweepCompletedLaws.bend as Laws

def pack(+height: Nat,word: Word(height)) -> U32:
  U32{Grid.fit(32n,height,word)}

def physical_column(+height: Nat,+word: Word(height)) ->
  {Charge.pack_prefix(height,0,word) == pack(height,Word.flip(height,word)) : U32}:
  +packed = Charge.pack_prefix(height,0,word)
  Equal.trans(U32,packed,Layout.word_mask(height,word),pack(height,Word.flip(height,word)),
    Equal.sym(U32,Layout.word_mask(height,word),packed,CatalogProof.mask_front(height,[],word)),
    Equal.sym(U32,pack(height,Word.flip(height,word)),Layout.word_mask(height,word),WordProof.mask_decode_column(height,word)))

def or_assoc(n: Nat,a: Word(n),b: Word(n),c: Word(n)) ->
  {Word.or(n,Word.or(n,a,b),c) == Word.or(n,a,Word.or(n,b,c)) : Word(n)}:
  match n a b c:
    case 0n WNil{} WNil{} WNil{}: {==}
    case 1n++k WCon{+x,+xs} WCon{+y,+ys} WCon{+z,+zs}:
      %Equal.sym(Bool,Bool.or(Bool.or(x,y),z),Bool.or(x,Bool.or(y,z)),Reflect.or_assoc(x,y,z)) :
        {WCon{_,Word.or(k,Word.or(k,xs,ys),zs)} == WCon{Bool.or(x,Bool.or(y,z)),Word.or(k,xs,Word.or(k,ys,zs))} : Word(1n+k)}
      W.cons(k,Bool.or(x,Bool.or(y,z)),Word.or(k,Word.or(k,xs,ys),zs),Word.or(k,xs,Word.or(k,ys,zs)),or_assoc(k,xs,ys,zs))

def merge_into(all: Bool,+n: Nat,+a: Word(n),+b: Word(n),+c: Word(n)) ->
  {Masks.merge(all,n,Masks.merge(all,n,a,b),c) == Masks.merge(all,n,a,Masks.merge(all,n,c,b)) : Word(n)}:
  match all:
    case True{}:
      Equal.trans(Word(n),Word.and(n,Word.and(n,a,b),c),Word.and(n,a,Word.and(n,b,c)),Word.and(n,a,Word.and(n,c,b)),
        Bit.and_assoc(n,a,b,c),Equal.cong(Word(n),Word(n),Word.and(n,a),Word.and(n,b,c),Word.and(n,c,b),Reflect.and_comm(n,b,c)))
    case False{}:
      Equal.trans(Word(n),Word.or(n,Word.or(n,a,b),c),Word.or(n,a,Word.or(n,b,c)),Word.or(n,a,Word.or(n,c,b)),
        or_assoc(n,a,b,c),Equal.cong(Word(n),Word(n),Word.or(n,a),Word.or(n,b,c),Word.or(n,c,b),Occupancy.or_comm(n,b,c)))

def merge_identity_right(all: Bool,+n: Nat,+word: Word(n)) ->
  {Masks.merge(all,n,word,Masks.fill(all,n)) == word : Word(n)}:
  match all:
    case False{}: Marker.or_word_zero(n,word)
    case True{}: Bit.and_ones(n,word)

def completed_physical(+all: Bool,+height: Nat,done: +List<Word(height)>,+carry: Word(height)) ->
  {Laws.combine_columns(all,height,done,carry) ==
    Masks.merge(all,height,carry,Masks.mask(all,List.length(&2,Word(height),done),height,Laws.columns(height,done))) : Word(height)}:
  match done:
    case Nil{}:
      Equal.sym(Word(height),Masks.merge(all,height,carry,Masks.fill(all,height)),carry,merge_identity_right(all,height,carry))
    case Con{+head,+tail}:
      +physical = Word.flip(height,head)
      +next = Masks.merge(all,height,carry,physical)
      +rest = Masks.mask(all,List.length(&2,Word(height),tail),height,Laws.columns(height,tail))
      Equal.trans(Word(height),Laws.combine_columns(all,height,tail,next),Masks.merge(all,height,next,rest),
        Masks.merge(all,height,carry,Masks.merge(all,height,rest,physical)),
        completed_physical(all,height,tail,next),merge_into(all,height,carry,physical,rest))

def Laws.codec_row_sweep_completed_physical_rows(all,height,done):
  +width = List.length(&2,Word(height),done)
  +columns = Laws.columns(height,done)
  +seed = Masks.fill(all,height)
  +mask = Masks.mask(all,width,height,columns)
  Equal.trans(Word(height),Laws.completed(all,height,done),Masks.merge(all,height,seed,mask),
    Masks.rows_mask(all,height,width,Grid.transpose(width,height,columns)),
    completed_physical(all,height,done,seed),
    Equal.trans(Word(height),Masks.merge(all,height,seed,mask),mask,
      Masks.rows_mask(all,height,width,Grid.transpose(width,height,columns)),
      MaskProof.merge_identity(all,height,mask),Masks.codec_roof_transposed_row_mask(all,width,height,columns)))

def all_pad(dst: Nat,src: Nat) ->
  {Grid.fit(dst,src,Masks.fill(True{},src)) == Cells.low_mask(dst,src) : Word(dst)}:
  match dst src:
    case 0n _: {==}
    case 1n+k 0n: {==}
    case 1n++k 1n++j:
      W.cons(k,True{},Grid.fit(k,j,Masks.fill(True{},j)),Cells.low_mask(k,j),all_pad(k,j))

def no_pad(dst: Nat,src: Nat) -> {Grid.fit(dst,src,Word.zero(src)) == Word.zero(dst) : Word(dst)}:
  match dst src:
    case 0n _: {==}
    case 1n+k 0n: {==}
    case 1n++k 1n++j:
      W.cons(k,False{},Grid.fit(k,j,Word.zero(j)),Word.zero(k),no_pad(k,j))

def merge_native(all: Bool,left: U32,right: U32) -> U32:
  match all:
    case True{}: U32.and(left,right)
    case False{}: U32.or(left,right)

def native_form(all: Bool,+a: Word(32n),+b: Word(32n)) ->
  {merge_native(all,U32{a},U32{b}) == U32{Masks.merge(all,32n,a,b)} : U32}:
  match all:
    case True{}: {==}
    case False{}: {==}

def packed_merge(+all: Bool,+height: Nat,+carry: Word(height),+column: Word(height)) ->
  {merge_native(all,pack(height,carry),Charge.pack_prefix(height,0,column)) ==
    pack(height,Masks.merge(all,height,carry,Word.flip(height,column))) : U32}:
  +raw = Charge.pack_prefix(height,0,column)
  +physical = Word.flip(height,column)
  +fitted = Grid.fit(32n,height,carry)
  +native = merge_native(all,pack(height,carry),raw)
  +middle = merge_native(all,pack(height,carry),pack(height,physical))
  +second = Grid.fit(32n,height,physical)
  +joined = Masks.merge(all,32n,fitted,second)
  +total = Grid.fit(32n,height,Masks.merge(all,height,carry,physical))
  Equal.trans(U32,native,middle,U32{total},
    Equal.cong(U32,U32,merge_native(all,pack(height,carry)),raw,pack(height,physical),physical_column(height,column)),
    Equal.trans(U32,middle,U32{joined},U32{total},native_form(all,fitted,second),
      W.u32(joined,total,MaskProof.fit_merge(all,32n,height,carry,physical))))

def completed_with(+height: Nat,done: +List<Word(height)>,+full: Word(height),+occupied: Word(height)) ->
  {Columns.masks(height,done,pack(height,full),pack(height,occupied)) ==
    Charge.PackedColumns{pack(height,Laws.combine_columns(True{},height,done,full)),
      pack(height,Laws.combine_columns(False{},height,done,occupied)),0} : Charge.PackedColumns}:
  match done:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +physical = Word.flip(height,head)
      +next_full = Masks.merge(True{},height,full,physical)
      +next_occupied = Masks.merge(False{},height,occupied,physical)
      +native_full = U32.and(pack(height,full),Charge.pack_prefix(height,0,head))
      +native_occupied = U32.or(pack(height,occupied),Charge.pack_prefix(height,0,head))
      +expected : Charge.PackedColumns = Charge.PackedColumns{pack(height,Laws.combine_columns(True{},height,tail,next_full)),
        pack(height,Laws.combine_columns(False{},height,tail,next_occupied)),0}
      %Equal.sym(U32,native_full,pack(height,next_full),packed_merge(True{},height,full,head)) :
        {Columns.masks(height,tail,_,native_occupied) == expected : Charge.PackedColumns}
      %Equal.sym(U32,native_occupied,pack(height,next_occupied),packed_merge(False{},height,occupied,head)) :
        {Columns.masks(height,tail,pack(height,next_full),_) == expected : Charge.PackedColumns}
      completed_with(height,tail,next_full,next_occupied)

def Laws.codec_row_sweep_completed_row_masks(height,done):
  +all = Masks.fill(True{},height)
  +none = Masks.fill(False{},height)
  +expected : Charge.PackedColumns = Charge.PackedColumns{pack(height,Laws.completed(True{},height,done)),
    pack(height,Laws.completed(False{},height,done)),0}
  +seed = Columns.seed(height)
  +low = Cells.low_mask(32n,height)
  +full = Equal.trans(U32,seed,U32{low},pack(height,all),Collapse.mask_exact(height),
    W.u32(low,Grid.fit(32n,height,all),Equal.sym(Word(32n),Grid.fit(32n,height,all),low,all_pad(32n,height))))
  +empty = W.u32(Word.zero(32n),Grid.fit(32n,height,none),
    Equal.sym(Word(32n),Grid.fit(32n,height,none),Word.zero(32n),no_pad(32n,height)))
  %Equal.sym(U32,seed,pack(height,all),full) :
    {Columns.masks(height,done,_,0) == expected : Charge.PackedColumns}
  %Equal.sym(U32,0,pack(height,none),empty) :
    {Columns.masks(height,done,pack(height,all),_) == expected : Charge.PackedColumns}
  completed_with(height,done,all,none)

def Laws.codec_row_sweep_completed_row_decoding(height,row,done,ones,zeros,fits,inside):
  +full = Laws.completed(True{},height,done)
  +occupied = Laws.completed(False{},height,done)
  +packed = Columns.masks(height,done,Columns.seed(height),0)
  +expected : Charge.PackedColumns = Charge.PackedColumns{pack(height,full),pack(height,occupied),0}
  %Equal.sym(Charge.PackedColumns,packed,expected,Laws.codec_row_sweep_completed_row_masks(height,done)) :
    {Laws.decode_row(row,pack(height,ones),pack(height,zeros),_) ==
      Decoder.observed(height,row,ones,zeros,full,occupied) : Free.Row}
  Decoder.codec_row_sweep_row_masks_physical(height,row,ones,zeros,full,occupied,fits,inside)

def observe_split(+below: Nat,+higher: Nat,+width: Nat,+bottom: Grid.Grid(below,width),+row: Word(width),+above: Grid.Grid(higher,width),
  +ones: Word(Nat.add(below,1n+higher)),+zeros: Word(Nat.add(below,1n+higher))) ->
  {Decoder.observed(Nat.add(below,1n+higher),below,ones,zeros,
    Masks.rows_mask(True{},Nat.add(below,1n+higher),width,Plane.stack(below,1n+higher,width,bottom,Grid.Line{row,above})),
    Masks.rows_mask(False{},Nat.add(below,1n+higher),width,Plane.stack(below,1n+higher,width,bottom,Grid.Line{row,above}))) ==
    Free.Row{Bool.not(Cells.bit(Nat.add(below,1n+higher),ones,below)),Bool.not(Cells.bit(Nat.add(below,1n+higher),zeros,below)),
      Masks.reduce(True{},width,row),Masks.reduce(False{},width,row),Plane.occupied(higher,width,above)} : Free.Row}:
  +height = Nat.add(below,1n+higher)
  +grid = Plane.stack(below,1n+higher,width,bottom,Grid.Line{row,above})
  +full = Masks.rows_mask(True{},height,width,grid)
  +occupied = Masks.rows_mask(False{},height,width,grid)
  +empty = Bool.not(Cells.bit(height,ones,below))
  +filled = Bool.not(Cells.bit(height,zeros,below))
  +all = Masks.reduce(True{},width,row)
  +some = Masks.reduce(False{},width,row)
  +seen = Plane.occupied(higher,width,above)
  +higher_cells = Bool.not(Decoder.zero_after(height,occupied,1n+below))
  %Equal.sym(Bool,Cells.bit(height,full,below),all,Plane.codec_row_sweep_mask_at_row(True{},below,higher,width,bottom,row,above)) :
    {Free.Row{empty,filled,_,Cells.bit(height,occupied,below),higher_cells} == Free.Row{empty,filled,all,some,seen} : Free.Row}
  %Equal.sym(Bool,Cells.bit(height,occupied,below),some,Plane.codec_row_sweep_mask_at_row(False{},below,higher,width,bottom,row,above)) :
    {Free.Row{empty,filled,all,_,higher_cells} == Free.Row{empty,filled,all,some,seen} : Free.Row}
  %Equal.sym(Bool,higher_cells,seen,Plane.codec_row_sweep_mask_above_row(below,higher,width,bottom,row,above)) :
    {Free.Row{empty,filled,all,some,_} == Free.Row{empty,filled,all,some,seen} : Free.Row}
  {==}

def Laws.codec_row_sweep_completed_row_at_split(below,higher,done,bottom,row,above,ones,zeros,fits,inside,layout):
  +height = Nat.add(below,1n+higher)
  +width = List.length(&2,Word(height),done)
  +grid = Grid.transpose(width,height,Laws.columns(height,done))
  +stacked = Plane.stack(below,1n+higher,width,bottom,Grid.Line{row,above})
  +read = Laws.decode_row(below,pack(height,ones),pack(height,zeros),Columns.masks(height,done,Columns.seed(height),0))
  +result : Free.Row = Free.Row{Bool.not(Cells.bit(height,ones,below)),Bool.not(Cells.bit(height,zeros,below)),
    Masks.reduce(True{},width,row),Masks.reduce(False{},width,row),Plane.occupied(higher,width,above)}
  +full = Laws.completed(True{},height,done)
  +occupied = Laws.completed(False{},height,done)
  Equal.trans(Free.Row,read,Decoder.observed(height,below,ones,zeros,full,occupied),result,
    Laws.codec_row_sweep_completed_row_decoding(height,below,done,ones,zeros,fits,inside),
    (%Equal.sym(Word(height),full,Masks.rows_mask(True{},height,width,grid),Laws.codec_row_sweep_completed_physical_rows(True{},height,done)) :
      {Decoder.observed(height,below,ones,zeros,_,occupied) == result : Free.Row}
     %Equal.sym(Word(height),occupied,Masks.rows_mask(False{},height,width,grid),Laws.codec_row_sweep_completed_physical_rows(False{},height,done)) :
      {Decoder.observed(height,below,ones,zeros,Masks.rows_mask(True{},height,width,grid),_) == result : Free.Row}
     %Equal.sym(Grid.Grid(height,width),grid,stacked,layout) :
      {Decoder.observed(height,below,ones,zeros,Masks.rows_mask(True{},height,width,_),Masks.rows_mask(False{},height,width,_)) == result : Free.Row}
     observe_split(below,higher,width,bottom,row,above,ones,zeros)))
