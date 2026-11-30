import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecPrefix.bend as Words
import ./Arithmetic.bend as A
import ./CodecCapCarrierLaws.bend as Laws
import ./CodecCapGeometry.bend as GeometryProofs
import ./CodecCapGeometryLaws.bend as Geometry
import ./CodecMaskLayout.bend as MaskProofs
import ./CodecMaskLayoutLaws.bend as Mask

def join_cut(+p: Nat, +n: Nat, cut: Geometry.Cut<p, n>) -> Word(Nat.add(p, n)):
  Geometry.Cut{head, tail} = cut
  Words.join(p, n, head, tail)

def join_put(+p: Nat, +n: Nat, +bit: Bool, cut: Geometry.Cut<p, n>) ->
  {join_cut(1n+p, n, Geometry.put_head(p, n, bit, cut)) ==
    WCon{bit, join_cut(p, n, cut)} : Word(1n+Nat.add(p, n))}:
  match cut:
    case Geometry.Cut{_, _}: {==}

def join_restores(+p: Nat, +n: Nat, +word: Word(Nat.add(p, n))) ->
  {join_cut(p, n, Geometry.cut_word(p, n, word)) == word : Word(Nat.add(p, n))}:
  match p word:
    case 0n rest: {==}
    case 1n+k WCon{+bit, +tail}:
      +cut = Geometry.cut_word(k, n, tail)
      +len = Nat.add(k, n)
      Equal.trans(Word(1n+len), join_cut(1n+k, n, Geometry.put_head(k, n, bit, cut)),
        WCon{bit, join_cut(k, n, cut)}, WCon{bit, tail}, join_put(k, n, bit, cut),
        Equal.cong(Word(len), Word(1n+len), rest => WCon{bit, rest}, join_cut(k, n, cut), tail, join_restores(k, n, tail)))

def flatten_cut(+k: Nat, +cut: Geometry.Cut<20n, Nat.mul(k, 20n)>,
  next: @+word: Word(Nat.mul(k, 20n)) -> {Laws.flatten(k, Geometry.split_columns(k, word)) == word : Word(Nat.mul(k, 20n))}) ->
  {Laws.flatten(1n+k, Geometry.use_cut(Geometry.Columns(1n+k), 20n, Nat.mul(k, 20n), cut,
      +head => +tail => Geometry.ColumnCons{head, Geometry.split_columns(k, tail)})) ==
    join_cut(20n, Nat.mul(k, 20n), cut) : Word(Nat.mul(1n+k, 20n))}:
  match cut:
    case Geometry.Cut{+head, +tail}:
      +n = Nat.mul(k, 20n)
      Equal.cong(Word(n), Word(Nat.add(20n, n)), rest => Words.join(20n, n, head, rest),
        Laws.flatten(k, Geometry.split_columns(k, tail)), tail, next(tail))

def flatten_split(+columns: Nat, +word: Word(Nat.mul(columns, 20n))) ->
  {Laws.flatten(columns, Geometry.split_columns(columns, word)) == word : Word(Nat.mul(columns, 20n))}:
  match columns word:
    case 0n WNil{}: {==}
    case 1n+k _:
      +n = Nat.mul(k, 20n)
      +cut = Geometry.cut_word(20n, n, word)
      Equal.trans(Word(Nat.add(20n, n)), Laws.flatten(1n+k, Geometry.split_columns(1n+k, word)),
        join_cut(20n, n, cut), word, flatten_cut(k, cut, +rest => flatten_split(k, rest)), join_restores(20n, n, word))

def scan_reversed(+columns: Nat, +extra: Nat, +layout: Geometry.Columns(columns), +acc: +List<Bool>) ->
  {Catalog.columns(Nat.add(columns, extra), 20n, Codec.collect(Nat.mul(columns, 20n), acc, Laws.flatten(columns, layout))) ==
    Laws.reverse_masks(columns, layout, Catalog.columns(extra, 20n, acc)) : +List<U32>}:
  match columns layout:
    case 0n Unit{}: {==}
    case 1n+k Geometry.ColumnCons{+head, +tail}:
      +n = Nat.mul(k, 20n)
      +tail_word = Laws.flatten(k, tail)
      +next_acc = Codec.collect(20n, acc, head)
      +a = Codec.collect(Nat.add(20n, n), acc, Words.join(20n, n, head, tail_word))
      +b = Codec.collect(n, next_acc, tail_word)
      +size : Nat = 1n+Nat.add(k, extra)
      +moved = Nat.add(k, 1n+extra)
      +earlier = Catalog.columns(1n+extra, 20n, next_acc)
      +front : +List<U32> = Con{Mask.word_mask(20n, head), Catalog.columns(extra, 20n, acc)}
      Equal.trans(+List<U32>, Catalog.columns(size, 20n, a), Catalog.columns(moved, 20n, b),
        Laws.reverse_masks(k, tail, front),
        Equal.trans(+List<U32>, Catalog.columns(size, 20n, a), Catalog.columns(size, 20n, b), Catalog.columns(moved, 20n, b),
          Equal.cong(+List<Bool>, +List<U32>, bits => Catalog.columns(size, 20n, bits), a, b,
            Mask.codec_collect_join_exact(20n, n, acc, head, tail_word)),
          Equal.cong(Nat, +List<U32>, c => Catalog.columns(c, 20n, b), size, moved,
            Equal.sym(Nat, moved, size, A.add_succ(k, extra)))),
        Equal.trans(+List<U32>, Catalog.columns(moved, 20n, b), Laws.reverse_masks(k, tail, earlier), Laws.reverse_masks(k, tail, front),
          scan_reversed(k, 1n+extra, tail, next_acc),
          Equal.cong(+List<U32>, +List<U32>, cols => Laws.reverse_masks(k, tail, cols), earlier, front,
            Mask.codec_catalog_last_column_exact(extra, 0n, 20n, acc, WNil{}, head))))

def same_reverse(+n: Nat, +layout: Geometry.Columns(n), +acc: +List<U32>) ->
  {Laws.reverse_masks(n, layout, acc) == List.reverse.go(&2, U32, Geometry.masks(n, layout), acc) : +List<U32>}:
  match n layout:
    case 0n Unit{}: {==}
    case 1n+k Geometry.ColumnCons{head, tail}: same_reverse(k, tail, Con{Mask.word_mask(20n, head), acc})

def catalog_masks_for_split(+word: Word(200n)) ->
  {Catalog.columns(10n, 20n, Codec.collect(200n, [], word)) ==
    Laws.reverse_masks(10n, Geometry.split_columns(10n, word), []) : +List<U32>}:
  +layout = Geometry.split_columns(10n, word)
  +from = Laws.flatten(10n, layout)
  +raw = Catalog.columns(10n, 20n, Codec.collect(200n, [], word))
  +rebuilt = Catalog.columns(10n, 20n, Codec.collect(200n, [], from))
  Equal.trans(+List<U32>, raw, rebuilt, Laws.reverse_masks(10n, layout, []),
    Equal.cong(Word(200n), +List<U32>, bits => Catalog.columns(10n, 20n, Codec.collect(200n, [], bits)),
      word, from, Equal.sym(Word(200n), from, word, flatten_split(10n, word))),
    scan_reversed(10n, 0n, layout, []))

def Laws.codec_cap_catalog_masks_exact(word):
  +layout = Geometry.split_columns(10n, word)
  +board = Geometry.decode_columns(layout)
  +raw = Catalog.columns(10n, 20n, Codec.collect(200n, [], word))
  +masks = Geometry.masks(10n, layout)
  +finish = List.reverse(&2, U32, Cells.columns(board))
  Equal.trans(+List<U32>, raw, Laws.reverse_masks(10n, layout, []), finish,
    catalog_masks_for_split(word),
    Equal.trans(+List<U32>, Laws.reverse_masks(10n, layout, []), List.reverse(&2, U32, masks), finish,
      same_reverse(10n, layout, []),
      Equal.cong(+List<U32>, +List<U32>, cols => List.reverse(&2, U32, cols), masks, Cells.columns(board),
        Equal.sym(+List<U32>, Cells.columns(board), masks, GeometryProofs.decoded_masks(layout)))))
