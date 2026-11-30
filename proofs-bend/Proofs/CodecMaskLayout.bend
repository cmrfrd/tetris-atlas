import Base
import ../Tetris/BoardCodec.bend as Code
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecPrefix.bend as Words
import ../Tetris/CodecCatalog.bend as Catalog
import ./Arithmetic.bend as A
import ./CodecHoleBound.bend as HoleBound
import ./RowRunLists.bend as RowBits
import ./FilterIndex.bend as FilterIndex
import ./Scan.bend as Scan
import ./CodecMaskLayoutLaws.bend as Laws

def zero_shift(+w: Nat, +b: Bool) ->
  {Word.shl.put(1n+w, b, Word.zero(1n+w)) == WCon{b, Word.zero(w)} : Word(1n+w)}:
  match w:
    case 0n: {==}
    case 1n+k:
      Equal.cong(Word(1n+k), Word(2n+k), tail => WCon{b, tail},
        Word.shl.put(1n+k, False{}, Word.zero(1n+k)), Word.zero(1n+k), zero_shift(k, False{}))

def physical_prefix(+w: Nat, +n: Nat, +b: Bool, +bits: +List<Bool>) ->
  {Word.shl.put(1n+w, b, Laws.physical_bits(1n+w, n, bits)) == WCon{b, Laws.physical_bits(w, n, bits)} : Word(1n+w)}:
  match w n bits:
    case 0n 0n _: {==}
    case 0n 1n+r Nil{}: {==}
    case 0n 1n+r Con{_, _}: {==}
    case 1n+k 0n _: zero_shift(1n+k, b)
    case 1n+k 1n+r Nil{}: zero_shift(1n+k, b)
    case 1n+k 1n+r Con{+head, +rest}:
      Equal.cong(Word(1n+k), Word(2n+k), tail => WCon{b, tail},
        Word.shl.put(1n+k, head, Laws.physical_bits(1n+k, r, rest)),
        WCon{head, Laws.physical_bits(k, r, rest)}, physical_prefix(k, r, head, rest))

def prepend_cell(bit: Bool, column: U32) -> U32:
  match bit:
    case False{}: U32.shln(column, 1n)
    case True{}: U32.or(1, U32.shln(column, 1n))

def append_word(bit: Bool, +word: Word(32n)) ->
  {prepend_cell(bit, U32{word}) == U32{Word.shl.put(32n, bit, word)} : U32}:
  match bit word:
    case False{} WCon{_, _}: {==}
    case True{} WCon{head, tail}:
      +shifted = Word.shl.put(31n, head, tail)
      Equal.cong(Word(31n), U32, rest => U32{WCon{True{}, rest}},
        Word.or(31n, Word.zero(31n), shifted), shifted, HoleBound.or_zero_left(31n, shifted))

def mask_push(+r: Nat, +bit: Bool, +rest: +List<Bool>,
  below: {Catalog.mask(r, rest) == U32{Laws.physical_bits(32n, r, rest)} : U32}) ->
  {prepend_cell(bit, Catalog.mask(r, rest)) == U32{WCon{bit, Laws.physical_bits(31n, r, rest)}} : U32}:
  +column = Catalog.mask(r, rest)
  +bits = Laws.physical_bits(32n, r, rest)
  +shifted : U32 = U32{Word.shl.put(32n, bit, bits)}
  Equal.trans(U32, prepend_cell(bit, column), prepend_cell(bit, U32{bits}),
    U32{WCon{bit, Laws.physical_bits(31n, r, rest)}},
    Equal.cong(U32, U32, value => prepend_cell(bit, value), column, U32{bits}, below),
    Equal.trans(U32, prepend_cell(bit, U32{bits}), shifted, U32{WCon{bit, Laws.physical_bits(31n, r, rest)}},
      append_word(bit, bits), Equal.cong(Word(32n), U32, cells => U32{cells},
        Word.shl.put(32n, bit, bits), WCon{bit, Laws.physical_bits(31n, r, rest)}, physical_prefix(31n, r, bit, rest))))

def Laws.codec_catalog_mask_layout_exact(rows, bits):
  match rows bits:
    case 0n _: {==}
    case 1n+r Nil{}: {==}
    case 1n+r Con{False{}, +rest}: mask_push(r, False{}, rest, Laws.codec_catalog_mask_layout_exact(r, rest))
    case 1n+r Con{True{}, +rest}: mask_push(r, True{}, rest, Laws.codec_catalog_mask_layout_exact(r, rest))

def Laws.codec_collect_join_exact(p, n, acc, head, tail):
  match p head:
    case 0n WNil{}: {==}
    case 1n+k WCon{bit, rest}: Laws.codec_collect_join_exact(k, n, Con{bit, acc}, rest, tail)

def collect_append(+n: Nat, +front: +List<Bool>, +tail: +List<Bool>, word: Word(n)) ->
  {Code.collect(n, List.append(&2, Bool, front, tail), word) ==
    List.append(&2, Bool, Code.collect(n, front, word), tail) : +List<Bool>}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{bit, rest}: collect_append(k, Con{bit, front}, tail, rest)

def collect_length(+n: Nat, +acc: +List<Bool>, word: Word(n)) ->
  {List.length(&2, Bool, Code.collect(n, acc, word)) == Nat.add(n, List.length(&2, Bool, acc)) : Nat}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{bit, rest}:
      +len = List.length(&2, Bool, acc)
      Equal.trans(Nat, List.length(&2, Bool, Code.collect(k, Con{bit, acc}, rest)),
        Nat.add(k, 1n+len), 1n+Nat.add(k, len), collect_length(k, Con{bit, acc}, rest), A.add_succ(k, len))

def mirror_length(+n: Nat, +word: Word(n)) ->
  {List.length(&2, Bool, Code.collect(n, [], word)) == n : Nat}:
  Equal.trans(Nat, List.length(&2, Bool, Code.collect(n, [], word)), Nat.add(n, 0n), n,
    collect_length(n, [], word), A.add_zero(n))

def mask_appended(+front: +List<Bool>, +tail: +List<Bool>) ->
  {Catalog.mask(List.length(&2, Bool, front), List.append(&2, Bool, front, tail)) ==
    Catalog.mask(List.length(&2, Bool, front), front) : U32}:
  match front:
    case Nil{}: {==}
    case Con{False{}, +rest}:
      +n = List.length(&2, Bool, rest)
      Equal.cong(U32, U32, col => U32.shln(col, 1n),
        Catalog.mask(n, List.append(&2, Bool, rest, tail)), Catalog.mask(n, rest), mask_appended(rest, tail))
    case Con{True{}, +rest}:
      +n = List.length(&2, Bool, rest)
      Equal.cong(U32, U32, col => U32.or(1, U32.shln(col, 1n)),
        Catalog.mask(n, List.append(&2, Bool, rest, tail)), Catalog.mask(n, rest), mask_appended(rest, tail))

def drop_appended(+front: +List<Bool>, +tail: +List<Bool>) ->
  {List.drop(&2, Bool, List.append(&2, Bool, front, tail), List.length(&2, Bool, front)) == tail : +List<Bool>}:
  match front tail:
    case Nil{} Nil{}: {==}
    case Nil{} Con{_, _}: {==}
    case Con{bit, rest} _: drop_appended(rest, tail)

def Laws.codec_collect_column_mask_exact(n, acc, word):
  +front = Code.collect(n, [], word)
  %Equal.sym(+List<Bool>, Code.collect(n, acc, word), List.append(&2, Bool, front, acc), collect_append(n, [], acc, word)) :
    {Catalog.mask(n, _) == Catalog.mask(n, front) : U32}
  %mirror_length(n, word) :
    {Catalog.mask(_, List.append(&2, Bool, front, acc)) == Catalog.mask(_, front) : U32}
  mask_appended(front, acc)

def Laws.codec_collect_drop_exact(n, acc, word):
  +front = Code.collect(n, [], word)
  %Equal.sym(+List<Bool>, Code.collect(n, acc, word), List.append(&2, Bool, front, acc), collect_append(n, [], acc, word)) :
    {List.drop(&2, Bool, _, n) == acc : +List<Bool>}
  %mirror_length(n, word) :
    {List.drop(&2, Bool, List.append(&2, Bool, front, acc), _) == acc : +List<Bool>}
  drop_appended(front, acc)

def Laws.codec_catalog_last_column_exact(columns, p, rows, acc, earlier, last):
  +before = Code.collect(p, acc, earlier)
  +word = Words.join(p, rows, earlier, last)
  +whole = Code.collect(Nat.add(p, rows), acc, word)
  +scanned = Code.collect(rows, before, last)
  +mask = Catalog.mask(rows, Code.collect(rows, [], last))
  +rest = Catalog.columns(columns, rows, before)
  Equal.trans(+List<U32>, Catalog.columns(1n+columns, rows, whole), Catalog.columns(1n+columns, rows, scanned),
    Con{mask, rest},
    Equal.cong(+List<Bool>, +List<U32>, bits => Catalog.columns(1n+columns, rows, bits), whole, scanned,
      Laws.codec_collect_join_exact(p, rows, acc, earlier, last)),
    Equal.trans(+List<U32>, Catalog.columns(1n+columns, rows, scanned),
      Con{mask, Catalog.columns(columns, rows, List.drop(&2, Bool, scanned, rows))}, Con{mask, rest},
      Equal.cong(U32, +List<U32>, column => Con{column, Catalog.columns(columns, rows, List.drop(&2, Bool, scanned, rows))},
        Catalog.mask(rows, scanned), mask, Laws.codec_collect_column_mask_exact(rows, before, last)),
      Equal.cong(+List<Bool>, +List<U32>, bits => Con{mask, Catalog.columns(columns, rows, bits)},
        List.drop(&2, Bool, scanned, rows), before, Laws.codec_collect_drop_exact(rows, before, last))))

def head_cell(bits: +List<Bool>) -> Bool:
  match bits:
    case Nil{}: False{}
    case Con{bit, rest}: bit

def listed_cell(+width: Nat, +rows: Nat, +row: Nat, +bits: +List<Bool>,
  physical: {Nat.is_lt(row, width) == True{} : Bool}, coded: {Nat.is_lt(row, rows) == True{} : Bool}) ->
  {Cells.bit(width, Laws.physical_bits(width, rows, bits), row) ==
    head_cell(List.drop(&2, Bool, bits, row)) : Bool}:
  match width rows row bits:
    case 0n _ _ _:
      Empty.absurd({Cells.bit(width, Laws.physical_bits(width, rows, bits), row) ==
        head_cell(List.drop(&2, Bool, bits, row)) : Bool}, Scan.lt_zero(row, physical))
    case 1n+w 0n _ _:
      Empty.absurd({Cells.bit(width, Laws.physical_bits(width, rows, bits), row) ==
        head_cell(List.drop(&2, Bool, bits, row)) : Bool}, Scan.lt_zero(row, coded))
    case 1n+w 1n+n 0n Nil{}: {==}
    case 1n+w 1n+n 0n Con{_, _}: {==}
    case 1n+w 1n+n 1n+r Nil{}: RowBits.bit_zero(w, r)
    case 1n+w 1n+n 1n+r Con{_, rest}: listed_cell(w, n, r, rest, physical, coded)

def catalog_cell(+n: Nat, +row: Nat, +bits: +List<Bool>,
  physical: {Nat.is_lt(row, 32n) == True{} : Bool}, coded: {Nat.is_lt(row, n) == True{} : Bool}) ->
  {Cells.cell(Catalog.mask(n, bits), row) == head_cell(List.drop(&2, Bool, bits, row)) : Bool}:
  +word = Laws.physical_bits(32n, n, bits)
  Equal.trans(Bool, Cells.cell(Catalog.mask(n, bits), row), Cells.bit(32n, word, row),
    head_cell(List.drop(&2, Bool, bits, row)),
    Equal.cong(U32, Bool, col => Cells.cell(col, row), Catalog.mask(n, bits), U32{word}, Laws.codec_catalog_mask_layout_exact(n, bits)),
    listed_cell(32n, n, row, bits, physical, coded))

def Laws.codec_catalog_mask_join_cell_exact(above, row, upper, bit, lower, physical, coded):
  +n = Nat.add(above, 1n+row)
  +full : Word(n) = Words.join(above, 1n+row, upper, WCon{bit, lower})
  +front : +List<Bool> = Con{bit, Code.collect(above, [], upper)}
  +joined = Code.collect(n, [], full)
  +split = Code.collect(row, front, lower)
  +same_bits = Laws.codec_collect_join_exact(above, 1n+row, [], upper, WCon{bit, lower})
  +physical_row = catalog_cell(n, row, joined, physical, coded)
  +same_row = Equal.cong(+List<Bool>, Bool, cells => head_cell(List.drop(&2, Bool, cells, row)),
    joined, split, same_bits)
  Equal.trans(Bool, Cells.cell(Laws.word_mask(n, full), row), head_cell(List.drop(&2, Bool, joined, row)), bit,
    physical_row,
    Equal.trans(Bool, head_cell(List.drop(&2, Bool, joined, row)), head_cell(List.drop(&2, Bool, split, row)), bit,
      same_row, Equal.cong(+List<Bool>, Bool, cells => head_cell(cells),
        List.drop(&2, Bool, split, row), front, Laws.codec_collect_drop_exact(row, front, lower))))

def mask_append_zero_step(bit: Bool, +tail: +List<Bool>,
  below: {Catalog.mask(1n+List.length(&2, Bool, tail), List.append(&2, Bool, tail, [False{}])) ==
    Catalog.mask(List.length(&2, Bool, tail), tail) : U32}) ->
  {Catalog.mask(2n+List.length(&2, Bool, tail), Con{bit, List.append(&2, Bool, tail, [False{}])}) ==
    Catalog.mask(1n+List.length(&2, Bool, tail), Con{bit, tail}) : U32}:
  match bit:
    case False{}:
      Equal.cong(U32, U32, mask => U32.shln(mask, 1n),
        Catalog.mask(1n+List.length(&2, Bool, tail), List.append(&2, Bool, tail, [False{}])),
        Catalog.mask(List.length(&2, Bool, tail), tail), below)
    case True{}:
      Equal.cong(U32, U32, mask => U32.or(1, U32.shln(mask, 1n)),
        Catalog.mask(1n+List.length(&2, Bool, tail), List.append(&2, Bool, tail, [False{}])),
        Catalog.mask(List.length(&2, Bool, tail), tail), below)

def mask_append_zero(+front: +List<Bool>) ->
  {Catalog.mask(1n+List.length(&2, Bool, front), List.append(&2, Bool, front, [False{}])) ==
    Catalog.mask(List.length(&2, Bool, front), front) : U32}:
  match front:
    case Nil{}: {==}
    case Con{+bit, +tail}: mask_append_zero_step(bit, tail, mask_append_zero(tail))

def Laws.codec_catalog_mask_top_zero_exact(n, word):
  +front = Code.collect(n, [], word)
  %Equal.sym(+List<Bool>, Code.collect(n, [False{}], word), List.append(&2, Bool, front, [False{}]),
    collect_append(n, [], [False{}], word)) :
    {Catalog.mask(1n+n, _) == Catalog.mask(n, front) : U32}
  %mirror_length(n, word) :
    {Catalog.mask(1n+_, List.append(&2, Bool, front, [False{}])) == Catalog.mask(_, front) : U32}
  mask_append_zero(front)

def ones_list(+n: Nat) -> +List<Bool>:
  match n:
    case 0n: []
    case 1n+k: Con{True{}, ones_list(k)}

def add_earlier_one(+n: Nat, +acc: +List<Bool>) ->
  {List.append(&2, Bool, ones_list(n), Con{True{}, acc}) == List.append(&2, Bool, ones_list(1n+n), acc) : +List<Bool>}:
  match n:
    case 0n: {==}
    case 1n+k:
      Equal.cong(+List<Bool>, +List<Bool>, rest => Con{True{}, rest},
        List.append(&2, Bool, ones_list(k), Con{True{}, acc}),
        List.append(&2, Bool, ones_list(1n+k), acc), add_earlier_one(k, acc))

def collect_ones(+n: Nat, +acc: +List<Bool>) ->
  {Code.collect(n, acc, Word.not(n, Word.zero(n))) == List.append(&2, Bool, ones_list(n), acc) : +List<Bool>}:
  match n:
    case 0n: {==}
    case 1n+k:
      Equal.trans(+List<Bool>, Code.collect(k, Con{True{}, acc}, Word.not(k, Word.zero(k))),
        List.append(&2, Bool, ones_list(k), Con{True{}, acc}), List.append(&2, Bool, ones_list(1n+k), acc),
        collect_ones(k, Con{True{}, acc}), add_earlier_one(k, acc))

def ones_bits(+width: Nat, +n: Nat) ->
  {Laws.physical_bits(width, n, List.append(&2, Bool, ones_list(n), [])) == Cells.low_mask(width, n) : Word(width)}:
  match width n:
    case 0n _: {==}
    case 1n+w 0n: {==}
    case 1n+w 1n+k:
      Equal.cong(Word(w), Word(1n+w), tail => WCon{True{}, tail},
        Laws.physical_bits(w, k, List.append(&2, Bool, ones_list(k), [])), Cells.low_mask(w, k), ones_bits(w, k))

def Laws.codec_catalog_mask_ones_exact(n):
  +bits = Code.collect(n, [], Word.not(n, Word.zero(n)))
  +wanted = List.append(&2, Bool, ones_list(n), [])
  Equal.trans(U32, Catalog.mask(n, bits), Catalog.mask(n, wanted), U32{Cells.low_mask(32n, n)},
    Equal.cong(+List<Bool>, U32, cells => Catalog.mask(n, cells), bits, wanted, collect_ones(n, [])),
    Equal.trans(U32, Catalog.mask(n, wanted), U32{Laws.physical_bits(32n, n, wanted)}, U32{Cells.low_mask(32n, n)},
      Laws.codec_catalog_mask_layout_exact(n, wanted),
      Equal.cong(Word(32n), U32, cells => U32{cells},
        Laws.physical_bits(32n, n, wanted), Cells.low_mask(32n, n), ones_bits(32n, n))))

def list_ones(bits: +List<Bool>) -> Nat:
  match bits:
    case Nil{}: 0n
    case Con{False{}, rest}: list_ones(rest)
    case Con{True{}, rest}: 1n+list_ones(rest)

def collect_ones_count(+n: Nat, +acc: +List<Bool>, word: Word(n)) ->
  {list_ones(Code.collect(n, acc, word)) == Nat.add(Cells.count(n, word), list_ones(acc)) : Nat}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{}, tail}: collect_ones_count(k, Con{False{}, acc}, tail)
    case 1n+k WCon{True{}, +tail}:
      Equal.trans(Nat, list_ones(Code.collect(k, Con{True{}, acc}, tail)),
        Nat.add(Cells.count(k, tail), 1n+list_ones(acc)), 1n+Nat.add(Cells.count(k, tail), list_ones(acc)),
        collect_ones_count(k, Con{True{}, acc}, tail), A.add_succ(Cells.count(k, tail), list_ones(acc)))

def no_truncate_count(+w: Nat, +bits: +List<Bool>, fits: {Nat.is_le(List.length(&2, Bool, bits), w) == True{} : Bool}) ->
  {Cells.count(w, Laws.physical_bits(w, List.length(&2, Bool, bits), bits)) == list_ones(bits) : Nat}:
  match w bits:
    case 0n Nil{}: {==}
    case 0n Con{_, _}:
      Empty.absurd({Cells.count(w, Laws.physical_bits(w, List.length(&2, Bool, bits), bits)) == list_ones(bits) : Nat},
        A.false_true(fits))
    case 1n+k Nil{}: FilterIndex.count_zero(1n+k)
    case 1n+k Con{False{}, tail}: no_truncate_count(k, tail, fits)
    case 1n+k Con{True{}, +tail}:
      Equal.cong(Nat, Nat, count => 1n+count,
        Cells.count(k, Laws.physical_bits(k, List.length(&2, Bool, tail), tail)), list_ones(tail),
        no_truncate_count(k, tail, fits))

def source_population(+n: Nat, +bits: +List<Bool>, +length: {List.length(&2, Bool, bits) == n : Nat},
  fits: {Nat.is_le(n, 32n) == True{} : Bool}) ->
  {Cells.count(32n, Laws.physical_bits(32n, n, bits)) == list_ones(bits) : Nat}:
  %length : {Cells.count(32n, Laws.physical_bits(32n, _, bits)) == list_ones(bits) : Nat}
  no_truncate_count(32n, bits, A.le_left(n, List.length(&2, Bool, bits), 32n,
    Equal.sym(Nat, List.length(&2, Bool, bits), n, length), fits))

def Laws.codec_catalog_mask_population_exact(n, word, fits):
  +bits = Code.collect(n, [], word)
  +mask = Laws.word_mask(n, word)
  +physical = Laws.physical_bits(32n, n, bits)
  +count = Cells.count(n, word)
  Equal.trans(Nat, Cells.column_count(mask), Cells.count(32n, physical), count,
    Equal.cong(U32, Nat, Cells.column_count, mask, U32{physical}, Laws.codec_catalog_mask_layout_exact(n, bits)),
    Equal.trans(Nat, Cells.count(32n, physical), list_ones(bits), count,
      source_population(n, bits, mirror_length(n, word), fits),
      Equal.trans(Nat, list_ones(bits), Nat.add(count, 0n), count, collect_ones_count(n, [], word), A.add_zero(count))))
