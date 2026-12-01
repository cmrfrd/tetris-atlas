import Base
import ./CodecCatalogColumnOrder.bend as Stats
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecPrefix.bend as Prefix
import ../Tetris/CodecCatalog.bend as Catalog
import ./Arithmetic.bend as A
import ./CodecCapCarrier.bend as CarrierProof
import ./CodecCapCarrierLaws.bend as Carrier
import ./CodecCapGeometryLaws.bend as Geometry
import ./CodecMaskLayout.bend as MaskProof
import ./CodecMaskLayoutLaws.bend as Mask
import ./CodecRoofGrid.bend as GridProof
import ./CodecRoofGridLaws.bend as Grid

import ./CodecRoofWordLaws.bend as Laws

def flip_snoc(+n: Nat,+bit: Bool,+w: Word(n)) ->
  {Laws.flip(1n+n,Laws.snoc(n,bit,w)) == WCon{bit,Laws.flip(n,w)} : Word(1n+n)}:
  match n w:
    case 0n WNil{}: {==}
    case 1n++k WCon{+b,+tail}:
      Equal.cong(Word(1n+k),Word(2n+k),rest => Laws.snoc(1n+k,b,rest),Laws.flip(1n+k,Laws.snoc(k,bit,tail)),
        WCon{bit,Laws.flip(k,tail)},flip_snoc(k,bit,tail))

def flip_twice(n: Nat,+w: Word(n)) -> {Laws.flip(n,Laws.flip(n,w)) == w : Word(n)}:
  match n w:
    case 0n WNil{}: {==}
    case 1n++k WCon{+b,+tail}:
      Equal.trans(Word(1n+k),Laws.flip(1n+k,Laws.snoc(k,b,Laws.flip(k,tail))),WCon{b,Laws.flip(k,Laws.flip(k,tail))},WCon{b,tail},
        flip_snoc(k,b,Laws.flip(k,tail)),Equal.cong(Word(k),Word(1n+k),rest => WCon{b,rest},Laws.flip(k,Laws.flip(k,tail)),tail,flip_twice(k,tail)))

def grid_roundtrip(n: Nat,grid: Grid.Grid(n,20n)) ->
  {Laws.from_columns(n,Laws.to_columns(n,grid)) == grid : Grid.Grid(n,20n)}:
  match n grid:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+head,+tail}:
      +front = Laws.flip(20n,Laws.flip(20n,head))
      +round = Laws.from_columns(k,Laws.to_columns(k,tail))
      Equal.trans(Grid.Grid(1n+k,20n),Grid.Line{front,round},Grid.Line{head,round},Grid.Line{head,tail},
        Equal.cong(Word(20n),Grid.Grid(1n+k,20n),bits => Grid.Line{bits,round},front,head,flip_twice(20n,head)),
        Equal.cong(Grid.Grid(k,20n),Grid.Grid(1n+k,20n),rest => Grid.Line{head,rest},round,tail,grid_roundtrip(k,tail)))

def column_roundtrip(n: Nat,layout: Geometry.Columns(n)) ->
  {Laws.to_columns(n,Laws.from_columns(n,layout)) == layout : Geometry.Columns(n)}:
  match n layout:
    case 0n Unit{}: {==}
    case 1n++k Geometry.ColumnCons{+head,+tail}:
      +front = Laws.flip(20n,Laws.flip(20n,head))
      +round = Laws.to_columns(k,Laws.from_columns(k,tail))
      Equal.trans(Geometry.Columns(1n+k),Geometry.ColumnCons{front,round},Geometry.ColumnCons{head,round},Geometry.ColumnCons{head,tail},
        Equal.cong(Word(20n),Geometry.Columns(1n+k),bits => Geometry.ColumnCons{bits,round},front,head,flip_twice(20n,head)),
        Equal.cong(Geometry.Columns(k),Geometry.Columns(1n+k),rest => Geometry.ColumnCons{head,rest},round,tail,column_roundtrip(k,tail)))

def cut_join(+p: Nat,+n: Nat,+head: Word(p),+tail: Word(n)) ->
  {Geometry.cut_word(p,n,Prefix.join(p,n,head,tail)) == Geometry.Cut{head,tail} : Geometry.Cut<p,n>}:
  match p head:
    case 0n WNil{}: {==}
    case 1n++k WCon{+bit,+rest}:
      +cut = Geometry.cut_word(k,n,Prefix.join(k,n,rest,tail))
      Equal.cong(Geometry.Cut<k,n>,Geometry.Cut<1n+k,n>,value => Geometry.put_head(k,n,bit,value),
        cut,Geometry.Cut{rest,tail},cut_join(k,n,rest,tail))

def split_flatten(n: Nat,columns: Geometry.Columns(n)) ->
  {Geometry.split_columns(n,Carrier.flatten(n,columns)) == columns : Geometry.Columns(n)}:
  match n columns:
    case 0n Unit{}: {==}
    case 1n++k Geometry.ColumnCons{+head,+tail}:
      +m = Nat.mul(k,20n)
      +suffix = Carrier.flatten(k,tail)
      +cut = Geometry.cut_word(20n,m,Prefix.join(20n,m,head,suffix))
      +next = Geometry.split_columns(k,suffix)
      Equal.trans(Geometry.Columns(1n+k),Geometry.use_cut(Geometry.Columns(1n+k),20n,m,cut,
          +first => +rest => Geometry.ColumnCons{first,Geometry.split_columns(k,rest)}),Geometry.ColumnCons{head,next},Geometry.ColumnCons{head,tail},
        Equal.cong(Geometry.Cut<20n,m>,Geometry.Columns(1n+k),
          value => Geometry.use_cut(Geometry.Columns(1n+k),20n,m,value,+first => +rest => Geometry.ColumnCons{first,Geometry.split_columns(k,rest)}),
          cut,Geometry.Cut{head,suffix},cut_join(20n,m,head,suffix)),
        Equal.cong(Geometry.Columns(k),Geometry.Columns(1n+k),rest => Geometry.ColumnCons{head,rest},next,tail,split_flatten(k,tail)))

def Laws.codec_roof_word_decode_encode(n,grid):
  +layout = Laws.to_columns(n,grid)
  Equal.trans(Grid.Grid(n,20n),Laws.decode(n,Laws.encode(n,grid)),Laws.from_columns(n,layout),grid,
    Equal.cong(Geometry.Columns(n),Grid.Grid(n,20n),value => Laws.from_columns(n,value),
      Geometry.split_columns(n,Carrier.flatten(n,layout)),layout,split_flatten(n,layout)),grid_roundtrip(n,grid))

def Laws.codec_roof_word_encode_decode(n,word):
  +layout = Geometry.split_columns(n,word)
  +flattened = Carrier.flatten(n,layout)
  Equal.trans(Word(Nat.mul(n,20n)),Laws.encode(n,Laws.decode(n,word)),flattened,word,
    Equal.cong(Geometry.Columns(n),Word(Nat.mul(n,20n)),value => Carrier.flatten(n,value),
      Laws.to_columns(n,Laws.from_columns(n,layout)),layout,column_roundtrip(n,layout)),CarrierProof.flatten_split(n,word))

def collect_snoc(+n: Nat,+bit: Bool,w: Word(n),+acc: +List<Bool>) ->
  {Codec.collect(1n+n,acc,Laws.snoc(n,bit,w)) == Con{bit,Codec.collect(n,acc,w)} : +List<Bool>}:
  match n w:
    case 0n WNil{}: {==}
    case 1n++k WCon{head,tail}: collect_snoc(k,bit,tail,Con{head,acc})

def low_bits(n: Nat,w: Word(n),+acc: +List<Bool>) -> +List<Bool>:
  match n w:
    case 0n WNil{}: acc
    case 1n+k WCon{head,tail}: Con{head,low_bits(k,tail,acc)}

def collect_flip(+n: Nat,w: Word(n),+acc: +List<Bool>) ->
  {Codec.collect(n,acc,Laws.flip(n,w)) == low_bits(n,w,acc) : +List<Bool>}:
  match n w:
    case 0n WNil{}: {==}
    case 1n++k WCon{+head,+tail}:
      +reverse = Laws.flip(k,tail)
      +listed = Codec.collect(k,acc,reverse)
      Equal.trans(+List<Bool>,Codec.collect(1n+k,acc,Laws.snoc(k,head,reverse)),Con{head,listed},Con{head,low_bits(k,tail,acc)},
        collect_snoc(k,head,reverse,acc),
        Equal.cong(+List<Bool>,+List<Bool>,rest => Con{head,rest},listed,low_bits(k,tail,acc),collect_flip(k,tail,acc)))

def fit_low_bits(width: Nat,n: Nat,word: Word(n)) ->
  {Mask.physical_bits(width,n,low_bits(n,word,[])) == Grid.fit(width,n,word) : Word(width)}:
  match width n word:
    case 0n _ _: {==}
    case 1n+w 0n WNil{}: {==}
    case 1n++w 1n++k WCon{+bit,+tail}:
      Equal.cong(Word(w),Word(1n+w),more => WCon{bit,more},Mask.physical_bits(w,k,low_bits(k,tail,[])),
        Grid.fit(w,k,tail),fit_low_bits(w,k,tail))

def mask_encode_column(+n: Nat,+word: Word(n)) ->
  {Mask.word_mask(n,Laws.flip(n,word)) == U32{Grid.fit(32n,n,word)} : U32}:
  +observed = Codec.collect(n,[],Laws.flip(n,word))
  +listed = low_bits(n,word,[])
  +packed : U32 = U32{Grid.fit(32n,n,word)}
  Equal.trans(U32,Catalog.mask(n,observed),Catalog.mask(n,listed),packed,
    Equal.cong(+List<Bool>,U32,bits => Catalog.mask(n,bits),observed,listed,collect_flip(n,word,[])),
    Equal.trans(U32,Catalog.mask(n,listed),U32{Mask.physical_bits(32n,n,listed)},packed,
      Mask.codec_catalog_mask_layout_exact(n,listed),
      Equal.cong(Word(32n),U32,bits => U32{bits},Mask.physical_bits(32n,n,listed),Grid.fit(32n,n,word),fit_low_bits(32n,n,word))))

def mask_decode_column(+n: Nat,+word: Word(n)) ->
  {U32{Grid.fit(32n,n,Laws.flip(n,word))} == Mask.word_mask(n,word) : U32}:
  +round = Laws.flip(n,Laws.flip(n,word))
  +result : U32 = U32{Grid.fit(32n,n,Laws.flip(n,word))}
  Equal.sym(U32,Mask.word_mask(n,word),result,Equal.trans(U32,Mask.word_mask(n,word),Mask.word_mask(n,round),result,
    Equal.cong(Word(n),U32,bits => Mask.word_mask(n,bits),word,round,
      Equal.sym(Word(n),round,word,flip_twice(n,word))),mask_encode_column(n,Laws.flip(n,word))))

def decoded_masks(n: Nat,layout: Geometry.Columns(n)) ->
  {Grid.native_columns(n,20n,Laws.from_columns(n,layout)) == Geometry.masks(n,layout) : +List<U32>}:
  match n layout:
    case 0n Unit{}: {==}
    case 1n++k Geometry.ColumnCons{+head,+tail}:
      +x : U32 = U32{Grid.fit(32n,20n,Laws.flip(20n,head))}
      +y = Mask.word_mask(20n,head)
      +a = Grid.native_columns(k,20n,Laws.from_columns(k,tail))
      +b = Geometry.masks(k,tail)
      Equal.trans(+List<U32>,Con{x,a},Con{y,a},Con{y,b},
        Equal.cong(U32,+List<U32>,value => Con{value,a},x,y,mask_decode_column(20n,head)),
        Equal.cong(+List<U32>,+List<U32>,value => Con{y,value},a,b,decoded_masks(k,tail)))

def Laws.codec_roof_word_catalog_stats(word):
  +layout = Geometry.split_columns(10n,word)
  +masks = Geometry.masks(10n,layout)
  +original = Catalog.columns(10n,20n,Codec.collect(200n,[],word))
  +native = Grid.native_columns(10n,20n,Laws.decode(10n,word))
  +reversed = List.reverse(&2,U32,masks)
  +observed = Carrier.reverse_masks(10n,layout,[])
  Equal.trans(Catalog.BoardStats,Catalog.measure(original),Catalog.measure(reversed),Catalog.measure(native),
    Equal.cong(+List<U32>,Catalog.BoardStats,Catalog.measure,original,reversed,
      Equal.trans(+List<U32>,original,observed,reversed,CarrierProof.catalog_masks_for_split(word),CarrierProof.same_reverse(10n,layout,[]))),
    Equal.trans(Catalog.BoardStats,Catalog.measure(reversed),Catalog.measure(masks),Catalog.measure(native),
      Stats.measure_reverse(masks),
      Equal.cong(+List<U32>,Catalog.BoardStats,Catalog.measure,masks,native,
        Equal.sym(+List<U32>,native,masks,decoded_masks(10n,layout)))))

def fit_same(n: Nat,word: Word(n)) -> {Grid.fit(n,n,word) == word : Word(n)}:
  match n word:
    case 0n WNil{}: {==}
    case 1n++k WCon{+head,+tail}:
      Equal.cong(Word(k),Word(1n+k),more => WCon{head,more},Grid.fit(k,k,tail),tail,fit_same(k,tail))

def Laws.codec_roof_word_from_collected(n,word):
  +other = Laws.flip(n,word)
  +round = Laws.flip(n,other)
  +listed = low_bits(n,other,[])
  +raw = Codec.collect(n,[],word)
  +seen = Codec.collect(n,[],round)
  +packed = Mask.physical_bits(n,n,listed)
  +matches = Equal.trans(+List<Bool>,raw,seen,listed,
    Equal.cong(Word(n),+List<Bool>,value => Codec.collect(n,[],value),word,round,
      Equal.sym(Word(n),round,word,flip_twice(n,word))),collect_flip(n,other,[]))
  Equal.trans(Word(n),Laws.from_collected(n,raw),Laws.flip(n,packed),word,
    Equal.cong(+List<Bool>,Word(n),bits => Laws.from_collected(n,bits),raw,listed,matches),
    Equal.trans(Word(n),Laws.flip(n,packed),round,word,
      Equal.cong(Word(n),Word(n),bits => Laws.flip(n,bits),packed,other,
        Equal.trans(Word(n),packed,Grid.fit(n,n,other),other,fit_low_bits(n,n,other),fit_same(n,other))),
      flip_twice(n,word)))
