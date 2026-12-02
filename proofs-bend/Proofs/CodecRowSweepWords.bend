import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecPrefix.bend as Prefix
import ./Arithmetic.bend as A
import ./CodecCapCarrier.bend as Carrier
import ./CodecCapGeometryLaws.bend as Cut
import ./CodecCatalogColumnOrder.bend as Order
import ./CodecFactorOrder.bend as Factor
import ./CodecMaskLayout.bend as MaskProof
import ./CodecMaskLayoutLaws.bend as Mask
import ./CodecRoofGrid.bend as GridProof
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofWord.bend as WordProof
import ./CodecRoofWordLaws.bend as Word
import ./CodecRowSweepWordsLaws.bend as Laws

def grid_from_list(+rows: Nat,+columns: Nat,+layout: Grid.Grid(rows,columns)) ->
  {Laws.to_grid(rows,columns,Grid.row_words(rows,columns,layout)) == layout : Grid.Grid(rows,columns)}:
  match rows layout:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+head,+tail}:
      Equal.cong(Grid.Grid(k,columns),Grid.Grid(1n+k,columns),rest => Grid.Line{head,rest},
        Laws.to_grid(k,columns,Grid.row_words(k,columns,tail)),tail,grid_from_list(k,columns,tail))

def predecessor(n: Nat) -> Nat:
  match n:
    case 0n: 0n
    case 1n+k: k

def list_from_grid(+rows: Nat,+columns: Nat,+layout: +List<Word(columns)>,
  sized: {List.length(&2,Word(columns),layout) == rows : Nat}) ->
  {Grid.row_words(rows,columns,Laws.to_grid(rows,columns,layout)) == layout : +List<Word(columns)>}:
  match rows layout:
    case 0n Nil{}: {==}
    case 0n Con{_,+tail}:
      +n = List.length(&2,Word(columns),tail)
      Empty.absurd({[] == layout : +List<Word(columns)>},Factor.impossible_zero(n,Equal.sym(Nat,1n+n,0n,sized)))
    case 1n+k Nil{}:
      Empty.absurd({Grid.row_words(1n+k,columns,Laws.to_grid(1n+k,columns,[])) == [] : +List<Word(columns)>},
        Factor.impossible_zero(k,sized))
    case 1n++k Con{+head,+tail}:
      Equal.cong(+List<Word(columns)>,+List<Word(columns)>,rest => Con{head,rest},
        Grid.row_words(k,columns,Laws.to_grid(k,columns,tail)),tail,
        list_from_grid(k,columns,tail,Equal.cong(Nat,Nat,predecessor,1n+List.length(&2,Word(columns),tail),1n+k,sized)))

def list_height(+rows: Nat,+columns: Nat,layout: Grid.Grid(rows,columns)) ->
  {List.length(&2,Word(columns),Grid.row_words(rows,columns,layout)) == rows : Nat}:
  match rows layout:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{_,+tail}:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,Word(columns),Grid.row_words(k,columns,tail)),k,list_height(k,columns,tail))

def split_flatten(+columns: Nat,+rows: Nat,+layout: Grid.Grid(columns,rows)) ->
  {Laws.split(columns,rows,Laws.flatten(columns,rows,layout)) == layout : Grid.Grid(columns,rows)}:
  match columns layout:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+head,+tail}:
      +n = Nat.mul(k,rows)
      +front = Word.flip(rows,head)
      +rest = Laws.flatten(k,rows,tail)
      +cut = Cut.cut_word(rows,n,Prefix.join(rows,n,front,rest))
      +decoded = Laws.split(k,rows,rest)
      +flip = Word.flip(rows,front)
      Equal.trans(Grid.Grid(1n+k,rows),Laws.split(1n+k,rows,Laws.flatten(1n+k,rows,layout)),
        Grid.Line{flip,decoded},Grid.Line{head,tail},
        Equal.cong(Cut.Cut<rows,n>,Grid.Grid(1n+k,rows),
          c => Cut.use_cut(Grid.Grid(1n+k,rows),rows,n,c,+a => +b => Grid.Line{Word.flip(rows,a),Laws.split(k,rows,b)}),
          cut,Cut.Cut{front,rest},WordProof.cut_join(rows,n,front,rest)),
        Equal.trans(Grid.Grid(1n+k,rows),Grid.Line{flip,decoded},Grid.Line{head,decoded},Grid.Line{head,tail},
          Equal.cong(Word(rows),Grid.Grid(1n+k,rows),w => Grid.Line{w,decoded},flip,head,WordProof.flip_twice(rows,head)),
          Equal.cong(Grid.Grid(k,rows),Grid.Grid(1n+k,rows),w => Grid.Line{head,w},decoded,tail,split_flatten(k,rows,tail))))

def flattened_cut(+k: Nat,+rows: Nat,+cut: Cut.Cut<rows,Nat.mul(k,rows)>,
  next: @+word: Word(Nat.mul(k,rows)) -> {Laws.flatten(k,rows,Laws.split(k,rows,word)) == word : Word(Nat.mul(k,rows))}) ->
  {Laws.flatten(1n+k,rows,Cut.use_cut(Grid.Grid(1n+k,rows),rows,Nat.mul(k,rows),cut,
      +a => +b => Grid.Line{Word.flip(rows,a),Laws.split(k,rows,b)})) ==
    Carrier.join_cut(rows,Nat.mul(k,rows),cut) : Word(Nat.mul(1n+k,rows))}:
  match cut:
    case Cut.Cut{+head,+tail}:
      +n = Nat.mul(k,rows)
      +front = Word.flip(rows,Word.flip(rows,head))
      +rest = Laws.flatten(k,rows,Laws.split(k,rows,tail))
      Equal.trans(Word(Nat.add(rows,n)),Prefix.join(rows,n,front,rest),Prefix.join(rows,n,head,rest),Prefix.join(rows,n,head,tail),
        Equal.cong(Word(rows),Word(Nat.add(rows,n)),w => Prefix.join(rows,n,w,rest),front,head,WordProof.flip_twice(rows,head)),
        Equal.cong(Word(n),Word(Nat.add(rows,n)),w => Prefix.join(rows,n,head,w),rest,tail,next(tail)))

def flatten_split(+columns: Nat,+rows: Nat,+word: Word(Nat.mul(columns,rows))) ->
  {Laws.flatten(columns,rows,Laws.split(columns,rows,word)) == word : Word(Nat.mul(columns,rows))}:
  match columns word:
    case 0n WNil{}: {==}
    case 1n++k _:
      +n = Nat.mul(k,rows)
      +cut = Cut.cut_word(rows,n,word)
      Equal.trans(Word(Nat.add(rows,n)),Laws.flatten(1n+k,rows,Laws.split(1n+k,rows,word)),Carrier.join_cut(rows,n,cut),word,
        flattened_cut(k,rows,cut,+rest => flatten_split(k,rows,rest)),Carrier.join_restores(rows,n,word))

def Laws.codec_row_sweep_decoded_height(rows,columns,word):
  list_height(rows,columns,Grid.transpose(columns,rows,Laws.split(columns,rows,word)))

def Laws.codec_row_sweep_decode_encode(rows,columns,reverse,sized):
  +row = Laws.to_grid(rows,columns,reverse)
  +layout = Grid.transpose(rows,columns,row)
  +decoded = Laws.split(columns,rows,Laws.flatten(columns,rows,layout))
  +view = Grid.transpose(columns,rows,layout)
  +result = Grid.transpose(columns,rows,decoded)
  Equal.trans(+List<Word(columns)>,Grid.row_words(rows,columns,result),Grid.row_words(rows,columns,row),reverse,
    Equal.cong(Grid.Grid(rows,columns),+List<Word(columns)>,grid => Grid.row_words(rows,columns,grid),result,row,
      Equal.trans(Grid.Grid(rows,columns),result,view,row,
        Equal.cong(Grid.Grid(columns,rows),Grid.Grid(rows,columns),grid => Grid.transpose(columns,rows,grid),decoded,layout,
          split_flatten(columns,rows,layout)),Grid.codec_roof_grid_transpose_involution(rows,columns,row))),
    list_from_grid(rows,columns,reverse,sized))

def Laws.codec_row_sweep_encode_decode(rows,columns,word):
  +layout = Laws.split(columns,rows,word)
  +row = Grid.transpose(columns,rows,layout)
  +decoded = Grid.row_words(rows,columns,row)
  +restored = Laws.to_grid(rows,columns,decoded)
  +result = Grid.transpose(rows,columns,restored)
  Equal.trans(Word(Nat.mul(columns,rows)),Laws.flatten(columns,rows,result),Laws.flatten(columns,rows,layout),word,
    Equal.cong(Grid.Grid(columns,rows),Word(Nat.mul(columns,rows)),grid => Laws.flatten(columns,rows,grid),result,layout,
      Equal.trans(Grid.Grid(columns,rows),result,Grid.transpose(rows,columns,row),layout,
        Equal.cong(Grid.Grid(rows,columns),Grid.Grid(columns,rows),grid => Grid.transpose(rows,columns,grid),restored,row,
          grid_from_list(rows,columns,row)),Grid.codec_roof_grid_transpose_involution(columns,rows,layout))),
    flatten_split(columns,rows,word))

def scan_catalog(+columns: Nat,+rows: Nat,+extra: Nat,+layout: Grid.Grid(columns,rows),+acc: +List<Bool>) ->
  {Catalog.columns(Nat.add(columns,extra),rows,Codec.collect(Nat.mul(columns,rows),acc,Laws.flatten(columns,rows,layout))) ==
    List.reverse.go(&2,U32,Grid.native_columns(columns,rows,layout),Catalog.columns(extra,rows,acc)) : +List<U32>}:
  match columns layout:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+head,+tail}:
      +n = Nat.mul(k,rows)
      +column = Word.flip(rows,head)
      +rest = Laws.flatten(k,rows,tail)
      +before = Codec.collect(Nat.add(rows,n),acc,Prefix.join(rows,n,column,rest))
      +next = Codec.collect(rows,acc,column)
      +after = Codec.collect(n,next,rest)
      +size : Nat = 1n+Nat.add(k,extra)
      +moved = Nat.add(k,1n+extra)
      +physical : U32 = U32{Grid.fit(32n,rows,head)}
      +earlier = Catalog.columns(1n+extra,rows,next)
      +middle : +List<U32> = Con{Mask.word_mask(rows,column),Catalog.columns(extra,rows,acc)}
      +front : +List<U32> = Con{physical,Catalog.columns(extra,rows,acc)}
      +native = Grid.native_columns(k,rows,tail)
      +result = List.reverse.go(&2,U32,native,front)
      Equal.trans(+List<U32>,Catalog.columns(size,rows,before),Catalog.columns(moved,rows,after),result,
        Equal.trans(+List<U32>,Catalog.columns(size,rows,before),Catalog.columns(size,rows,after),Catalog.columns(moved,rows,after),
          Equal.cong(+List<Bool>,+List<U32>,bits => Catalog.columns(size,rows,bits),before,after,
            Mask.codec_collect_join_exact(rows,n,acc,column,rest)),
          Equal.cong(Nat,+List<U32>,c => Catalog.columns(c,rows,after),size,moved,
            Equal.sym(Nat,moved,size,A.add_succ(k,extra)))),
        Equal.trans(+List<U32>,Catalog.columns(moved,rows,after),List.reverse.go(&2,U32,native,earlier),result,
          scan_catalog(k,rows,1n+extra,tail,next),
          Equal.cong(+List<U32>,+List<U32>,cols => List.reverse.go(&2,U32,native,cols),earlier,front,
            Equal.trans(+List<U32>,earlier,middle,front,
              Mask.codec_catalog_last_column_exact(extra,0n,rows,acc,WNil{},column),
              Equal.cong(U32,+List<U32>,word => Con{word,Catalog.columns(extra,rows,acc)},Mask.word_mask(rows,column),physical,
                WordProof.mask_encode_column(rows,head))))))

def Laws.codec_row_sweep_catalog_columns(rows,columns,reverse):
  +grid = Grid.transpose(rows,columns,Laws.to_grid(rows,columns,reverse))
  +bits = Codec.collect(Nat.mul(columns,rows),[],Laws.flatten(columns,rows,grid))
  +reference = List.reverse(&2,U32,Grid.native_columns(columns,rows,grid))
  Equal.trans(+List<U32>,Catalog.columns(columns,rows,bits),Catalog.columns(Nat.add(columns,0n),rows,bits),reference,
    Equal.cong(Nat,+List<U32>,c => Catalog.columns(c,rows,bits),columns,Nat.add(columns,0n),Equal.sym(Nat,Nat.add(columns,0n),columns,A.add_zero(columns))),
    scan_catalog(columns,rows,0n,grid,[]))

def Laws.codec_row_sweep_catalog_measure(rows,columns,word):
  +size = Nat.mul(columns,rows)
  +reverse = Laws.decode(rows,columns,word)
  +encoded = Laws.encode(rows,columns,reverse)
  +original = Catalog.columns(columns,rows,Codec.collect(size,[],word))
  +read = Catalog.columns(columns,rows,Codec.collect(size,[],encoded))
  +grid = Grid.transpose(rows,columns,Laws.to_grid(rows,columns,reverse))
  +native = Grid.native_columns(columns,rows,grid)
  +flipped = List.reverse(&2,U32,native)
  Equal.trans(Catalog.BoardStats,Catalog.measure(original),Catalog.measure(flipped),Catalog.measure(native),
    Equal.cong(+List<U32>,Catalog.BoardStats,Catalog.measure,original,flipped,
      Equal.trans(+List<U32>,original,read,flipped,
        Equal.cong(Word(size),+List<U32>,w => Catalog.columns(columns,rows,Codec.collect(size,[],w)),word,encoded,
          Equal.sym(Word(size),encoded,word,Laws.codec_row_sweep_encode_decode(rows,columns,word))),
        Laws.codec_row_sweep_catalog_columns(rows,columns,reverse))),
    Order.measure_reverse(native))

def Laws.codec_row_sweep_decode_grid_rows(rows,columns,word):
  list_from_grid(rows,columns,Laws.decode(rows,columns,word),Laws.codec_row_sweep_decoded_height(rows,columns,word))
