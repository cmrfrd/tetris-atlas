import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecMaskLayoutLaws.bend as Layout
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
import ./Collapse.bend as Collapse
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
