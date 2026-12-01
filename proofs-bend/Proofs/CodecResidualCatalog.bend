import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/Cells.bend as Cells
import ./Arithmetic.bend as A
import ./CodecCapCarrier.bend as Carrier
import ./CodecCapGeometryLaws.bend as Split
import ../Tetris/CodecPrefix.bend as Words
import ./CodecMaskLayout.bend as MaskProof
import ./CodecMaskLayoutLaws.bend as Mask
import ./CodecPrefixChargeLaws.bend as Prefix
import ./CodecResidualColumns.bend as ColumnsProof
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecResidualCatalogLaws.bend as Laws

def mask_front(+rows: Nat,+acc: +List<Bool>,+head: Word(rows)) ->
  {Catalog.mask(rows,Codec.collect(rows,acc,head)) == Prefix.pack_prefix(rows,0,head) : U32}:
  Equal.trans(U32,Catalog.mask(rows,Codec.collect(rows,acc,head)),Mask.word_mask(rows,head),Prefix.pack_prefix(rows,0,head),
    Mask.codec_collect_column_mask_exact(rows,acc,head),
    (%A.add_zero(rows) : {Catalog.mask(_,Codec.collect(rows,[],head)) == Prefix.pack_prefix(rows,0,head) : U32}
     Columns.codec_residual_catalog_word_mask(rows,0n,[],head)))

def advance_stats(+rows: Nat,+before: Nat,+acc: +List<Bool>,+head: Word(rows)) ->
  {Catalog.measure(Catalog.columns(1n+before,rows,Codec.collect(rows,acc,head))) ==
    Laws.add_word(rows,head,Catalog.measure(Catalog.columns(before,rows,acc))) : Catalog.BoardStats}:
  +scanned = Codec.collect(rows,acc,head)
  %Equal.sym(U32,Catalog.mask(rows,scanned),Prefix.pack_prefix(rows,0,head),mask_front(rows,acc,head)) :
    {Catalog.measure(Con{_,Catalog.columns(before,rows,List.drop(&2,Bool,scanned,rows))}) ==
      Laws.add_word(rows,head,Catalog.measure(Catalog.columns(before,rows,acc))) : Catalog.BoardStats}
  %Equal.sym(+List<Bool>,List.drop(&2,Bool,scanned,rows),acc,Mask.codec_collect_drop_exact(rows,acc,head)) :
    {Catalog.measure(Con{Prefix.pack_prefix(rows,0,head),Catalog.columns(before,rows,_)}) ==
      Laws.add_word(rows,head,Catalog.measure(Catalog.columns(before,rows,acc))) : Catalog.BoardStats}
  {==}

def layout_after(+rows: Nat,+left: Nat,cut: Split.Cut<rows,Nat.mul(left,rows)>) -> +List<Word(rows)>:
  Split.use_cut(+List<Word(rows)>,rows,Nat.mul(left,rows),cut,
    +head => +tail => Con{head,Laws.layout(rows,left,tail)})

def length_cut(+rows: Nat,+left: Nat,+cut: Split.Cut<rows,Nat.mul(left,rows)>,
  next: @+tail: Word(Nat.mul(left,rows)) -> {List.length(&2,Word(rows),Laws.layout(rows,left,tail)) == left : Nat}) ->
  {List.length(&2,Word(rows),layout_after(rows,left,cut)) == 1n+left : Nat}:
  match cut:
    case Split.Cut{_,+tail}:
      Equal.cong(Nat,Nat,x => 1n+x,List.length(&2,Word(rows),Laws.layout(rows,left,tail)),left,next(tail))

def Laws.codec_catalog_layout_length(rows,columns,word):
  match columns:
    case 0n: {==}
    case 1n+k:
      length_cut(rows,k,Split.cut_word(rows,Nat.mul(k,rows),word),
        +tail => Laws.codec_catalog_layout_length(rows,k,tail))

def bits_join(+p: Nat,+n: Nat,+head: Word(p),+tail: Word(n)) ->
  {Columns.bits(Nat.add(p,n),Words.join(p,n,head,tail)) ==
    List.append(&2,Bool,Columns.bits(p,head),Columns.bits(n,tail)) : +List<Bool>}:
  match p head:
    case 0n WNil{}: {==}
    case 1n+k WCon{+bit,+rest}:
      +before = Columns.bits(Nat.add(k,n),Words.join(k,n,rest,tail))
      +after = List.append(&2,Bool,Columns.bits(k,rest),Columns.bits(n,tail))
      Equal.cong(+List<Bool>,+List<Bool>,bits => Con{bit,bits},before,after,bits_join(k,n,rest,tail))

def flatten_cut(+rows: Nat,+k: Nat,+cut: Split.Cut<rows,Nat.mul(k,rows)>,
  next: @+tail: Word(Nat.mul(k,rows)) ->
    {Columns.flatten(rows,Laws.layout(rows,k,tail)) == Columns.bits(Nat.mul(k,rows),tail) : +List<Bool>}) ->
  {Columns.flatten(rows,layout_after(rows,k,cut)) ==
    Columns.bits(Nat.mul(1n+k,rows),Carrier.join_cut(rows,Nat.mul(k,rows),cut)) : +List<Bool>}:
  match cut:
    case Split.Cut{+head,+tail}:
      +n = Nat.mul(k,rows)
      +front = Columns.bits(rows,head)
      +a = Columns.flatten(rows,Laws.layout(rows,k,tail))
      +b = Columns.bits(n,tail)
      +end = Columns.bits(Nat.add(rows,n),Words.join(rows,n,head,tail))
      Equal.trans(+List<Bool>,List.append(&2,Bool,front,a),List.append(&2,Bool,front,b),end,
        Equal.cong(+List<Bool>,+List<Bool>,bits => List.append(&2,Bool,front,bits),a,b,next(tail)),
        Equal.sym(+List<Bool>,end,List.append(&2,Bool,front,b),bits_join(rows,n,head,tail)))

def Laws.codec_catalog_layout_flattens(rows,columns,word):
  match columns word:
    case 0n WNil{}: {==}
    case 1n+k _:
      +n = Nat.mul(k,rows)
      +cut = Split.cut_word(rows,n,word)
      +joined = Carrier.join_cut(rows,n,cut)
      +total = Nat.add(rows,n)
      Equal.trans(+List<Bool>,Columns.flatten(rows,Laws.layout(rows,1n+k,word)),Columns.bits(total,joined),
        Columns.bits(total,word),flatten_cut(rows,k,cut,+tail => Laws.codec_catalog_layout_flattens(rows,k,tail)),
        Equal.cong(Word(total),+List<Bool>,Columns.bits(total),joined,word,Carrier.join_restores(rows,n,word)))

def MeasureTail(+rows: Nat,+k: Nat) -> Type:
  @+tail: Word(Nat.mul(k,rows)) -> @+before: Nat -> @+acc: +List<Bool> ->
    {Catalog.measure(Catalog.columns(Nat.add(k,before),rows,Codec.collect(Nat.mul(k,rows),acc,tail))) ==
      Laws.summarize(rows,Laws.layout(rows,k,tail),Catalog.measure(Catalog.columns(before,rows,acc))) : Catalog.BoardStats}

def measure_cut(+rows: Nat,+k: Nat,+before: Nat,+acc: +List<Bool>,+cut: Split.Cut<rows,Nat.mul(k,rows)>,next: MeasureTail(rows,k)) ->
  {Catalog.measure(Catalog.columns(1n+Nat.add(k,before),rows,
    Codec.collect(Nat.mul(1n+k,rows),acc,Carrier.join_cut(rows,Nat.mul(k,rows),cut)))) ==
    Laws.summarize(rows,layout_after(rows,k,cut),Catalog.measure(Catalog.columns(before,rows,acc))) : Catalog.BoardStats}:
  match cut:
    case Split.Cut{+head,+tail}:
      +n = Nat.mul(k,rows)
      +before_stats = Catalog.measure(Catalog.columns(before,rows,acc))
      +size : Nat = 1n+Nat.add(k,before)
      +moved = Nat.add(k,1n+before)
      +all = Codec.collect(Nat.add(rows,n),acc,Words.join(rows,n,head,tail))
      +acc_after = Codec.collect(rows,acc,head)
      +after = Codec.collect(n,acc_after,tail)
      +words = Laws.layout(rows,k,tail)
      +next_stats = Catalog.measure(Catalog.columns(1n+before,rows,acc_after))
      +added = Laws.add_word(rows,head,before_stats)
      +end = Laws.summarize(rows,words,added)
      %Equal.sym(+List<Bool>,all,after,Mask.codec_collect_join_exact(rows,n,acc,head,tail)) :
        {Catalog.measure(Catalog.columns(size,rows,_)) == end : Catalog.BoardStats}
      %A.add_succ(k,before) : {Catalog.measure(Catalog.columns(_,rows,after)) == end : Catalog.BoardStats}
      Equal.trans(Catalog.BoardStats,Catalog.measure(Catalog.columns(moved,rows,after)),Laws.summarize(rows,words,next_stats),end,
        next(tail,1n+before,acc_after),
        Equal.cong(Catalog.BoardStats,Catalog.BoardStats,stats => Laws.summarize(rows,words,stats),next_stats,added,
          advance_stats(rows,before,acc,head)))

def Laws.codec_catalog_layout_measures(rows,columns,word,before,acc):
  match columns word:
    case 0n WNil{}: {==}
    case 1n+k _:
      +n = Nat.mul(k,rows)
      +total = Nat.add(rows,n)
      +cut = Split.cut_word(rows,n,word)
      +joined = Carrier.join_cut(rows,n,cut)
      %Carrier.join_restores(rows,n,word) :
        {Catalog.measure(Catalog.columns(1n+Nat.add(k,before),rows,Codec.collect(total,acc,_))) ==
          Laws.summarize(rows,Laws.layout(rows,1n+k,word),Catalog.measure(Catalog.columns(before,rows,acc))) : Catalog.BoardStats}
      measure_cut(rows,k,before,acc,cut,
        +tail => +earlier => +bits => Laws.codec_catalog_layout_measures(rows,k,tail,earlier,bits))
