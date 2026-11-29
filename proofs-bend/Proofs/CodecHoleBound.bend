import Base
import ../Tetris/BoardCodec.bend as Board
import ./Arithmetic.bend as N
import ./CodecCap.bend as Difference
import ./Height.bend as Height
import ./PotentialCount.bend as Bounds
import ./CodecHoleBoundLaws.bend as Laws
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/Game.bend as Game
import ../Tetris/Solid.bend as Solid

def height_cons_mono(+a: Nat, +b: Nat, +bit: Bool, smaller: {Nat.is_le(a, b) == True{} : Bool}) ->
  {Nat.is_le(Cells.height_cons(bit, a), Cells.height_cons(bit, b)) == True{} : Bool}:
  match a b bit:
    case 0n 0n h: N.le_refl(Cells.weight(h))
    case 0n 1n+k False{}: {==}
    case 0n 1n+k True{}: {==}
    case 1n+k 0n h:
      Empty.absurd({Nat.is_le(2n+k, Cells.weight(h)) == True{} : Bool}, N.false_true(smaller))
    case 1n+k 1n+m h: smaller

def height_next(+bit: Bool, +height: Nat) -> {Nat.is_le(Cells.height_cons(bit, height), 1n+height) == True{} : Bool}:
  match bit height:
    case False{} 0n: {==}
    case True{} 0n: {==}
    case _ 1n+k: N.le_refl(2n+k)

def shift_in_bound(+n: Nat, +word: Word(n), +bit: Bool) ->
  {Nat.is_le(Cells.height(n, Word.shl.put(n, bit, word)), Cells.height_cons(bit, Cells.height(n, word))) == True{} : Bool}:
  match n word:
    case 0n WNil{}: N.zero_le(Cells.weight(bit))
    case 1n++k WCon{+head, +tail}:
      height_cons_mono(Cells.height(k, Word.shl.put(k, head, tail)), Cells.height_cons(head, Cells.height(k, tail)), bit,
        shift_in_bound(k, tail, head))

def shift_at_most_one(+n: Nat, +word: Word(n), +bit: Bool) ->
  {Nat.is_le(Cells.height(n, Word.shl.put(n, bit, word)), 1n+Cells.height(n, word)) == True{} : Bool}:
  N.le_trans(Cells.height(n, Word.shl.put(n, bit, word)), Cells.height_cons(bit, Cells.height(n, word)), 1n+Cells.height(n, word),
    shift_in_bound(n, word, bit), height_next(bit, Cells.height(n, word)))

def or_zero_left(+n: Nat, +word: Word(n)) -> {Word.or(n, Word.zero(n), word) == word : Word(n)}:
  match n word:
    case 0n WNil{}: {==}
    case 1n++k WCon{+bit, +tail}:
      Equal.cong(Word(k), Word(1n+k), rest => WCon{bit, rest}, Word.or(k, Word.zero(k), tail), tail, or_zero_left(k, tail))

def push_zero(+column: U32) ->
  {Nat.is_le(Cells.column_height(U32.shln(column, 1n)), 1n+Cells.column_height(column)) == True{} : Bool}:
  match column:
    case U32{WCon{+bit, +tail}}: shift_at_most_one(32n, WCon{bit, tail}, False{})

def push_one(+column: U32) ->
  {Nat.is_le(Cells.column_height(U32.or(1, U32.shln(column, 1n))), 1n+Cells.column_height(column)) == True{} : Bool}:
  match column:
    case U32{WCon{+bit, +tail}}:
      +shifted = Word.shl.put(31n, bit, tail)
      %Equal.sym(Word(31n), Word.or(31n, Word.zero(31n), shifted), shifted, or_zero_left(31n, shifted)) :
        {Nat.is_le(Cells.height(32n, WCon{True{}, _}), 1n+Cells.height(32n, WCon{bit, tail})) == True{} : Bool}
      shift_at_most_one(32n, WCon{bit, tail}, True{})

def mask_bound(+rows: Nat, +bits: +List<Bool>) ->
  {Nat.is_le(Cells.column_height(Catalog.mask(rows, bits)), rows) == True{} : Bool}:
  match rows bits:
    case 0n _: {==}
    case 1n+k Nil{}: {==}
    case 1n++k Con{False{}, +tail}:
      +column = Catalog.mask(k, tail)
      N.le_trans(Cells.column_height(U32.shln(column, 1n)), 1n+Cells.column_height(column), 1n+k,
        push_zero(column), mask_bound(k, tail))
    case 1n++k Con{True{}, +tail}:
      +column = Catalog.mask(k, tail)
      N.le_trans(Cells.column_height(U32.or(1, U32.shln(column, 1n))), 1n+Cells.column_height(column), 1n+k,
        push_one(column), mask_bound(k, tail))

def Laws.codec_catalog_mask_height(rows, bits):
  +column = Catalog.mask(rows, bits)
  N.le_left(Cells.column_height(column), Game.height(column), rows,
    Equal.sym(Nat, Game.height(column), Cells.column_height(column), Height.exact(column)), mask_bound(rows, bits))

def nonzero_to_zero_impossible(+k: Nat, equal: {1n+k == 0n : Nat}) -> Empty:
  N.false_true(Equal.cong(Nat, Bool, value => Nat.is_eq(value, 0n), 1n+k, 0n, equal))

def height_from_zero_count(+n: Nat, +word: Word(n), empty: {Cells.count(n, word) == 0n : Nat}) ->
  {Cells.height(n, word) == 0n : Nat}:
  match n word:
    case 0n WNil{}: {==}
    case 1n++k WCon{False{}, +tail}:
      Equal.cong(Nat, Nat, h => Cells.height_cons(False{}, h), Cells.height(k, tail), 0n,
        height_from_zero_count(k, tail, empty))
    case 1n++k WCon{True{}, +tail}:
      Empty.absurd({Cells.height(1n+k, WCon{True{}, tail}) == 0n : Nat}, nonzero_to_zero_impossible(Cells.count(k, tail), empty))

def omit_at_least_one(+rows: Nat, +k: Nat) -> {Nat.is_le(Nat.sub(rows, 1n+k), Nat.sub(rows, 1n)) == True{} : Bool}:
  match rows:
    case 0n: {==}
    case 1n: {==}
    case 2n+r: N.sub_le(1n+r, k)

def bounded_by_count(+n: Nat, +word: Word(n), +rows: Nat, +filled: Nat, exact: {Cells.count(n, word) == filled : Nat},
  fits: {Nat.is_le(Cells.height(n, word), rows) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(Cells.height(n, word), filled), Nat.sub(rows, 1n)) == True{} : Bool}:
  match filled:
    case 0n:
      +height = Cells.height(n, word)
      N.le_left(0n, Nat.sub(height, 0n), Nat.sub(rows, 1n),
        Equal.cong(Nat, Nat, x => Nat.sub(x, 0n), 0n, height, Equal.sym(Nat, height, 0n, height_from_zero_count(n, word, exact))),
        N.zero_le(Nat.sub(rows, 1n)))
    case 1n++k:
      +height = Cells.height(n, word)
      N.le_trans(Nat.sub(height, 1n+k), Nat.sub(rows, 1n+k), Nat.sub(rows, 1n),
        Difference.sub_monotone(1n+k, height, rows, fits), omit_at_least_one(rows, k))

def Laws.codec_packed_column_hole_bound(rows, column, fits):
  match column:
    case U32{+word}:
      +column = {U32{word} : U32}
      +physical = Cells.height(32n, word)
      +filled = Cells.count(32n, word)
      %Equal.sym(Nat, Game.height(column), physical, Height.exact(column)) :
        {Nat.is_le(Nat.sub(_, filled), Nat.sub(rows, 1n)) == True{} : Bool}
      bounded_by_count(32n, word, rows, filled, {==},
        N.le_left(Game.height(column), physical, rows, Height.exact(column), fits))

def add_column_holes(+column: U32, stats: Catalog.BoardStats) ->
  {Laws.charged(Catalog.add_column(column, Cells.column_count(column), stats)) ==
    Nat.add(Laws.charged(stats), Laws.packed_holes(column)) : Nat}:
  match stats:
    case Catalog.Stats{common, occupied, total, holes}: {==}

def Laws.codec_catalog_holes_bounded(columns, rows, bits):
  match columns:
    case 0n: {==}
    case 1n++k:
      +column = Catalog.mask(rows, bits)
      +rest = List.drop(&2, Bool, bits, rows)
      +stats = Catalog.measure(Catalog.columns(k, rows, rest))
      +limit = Nat.sub(rows, 1n)
      +tail_limit = Nat.mul(k, limit)
      +head_count = Laws.packed_holes(column)
      +tail_count = Laws.charged(stats)
      %Equal.sym(Nat, Laws.charged(Catalog.add_column(column, Cells.column_count(column), stats)),
        Nat.add(tail_count, head_count), add_column_holes(column, stats)) :
        {Nat.is_le(_, Nat.add(limit, tail_limit)) == True{} : Bool}
      %N.add_comm(tail_limit, limit) : {Nat.is_le(Nat.add(tail_count, head_count), _) == True{} : Bool}
      Bounds.add_both(tail_count, tail_limit, head_count, limit,
        Laws.codec_catalog_holes_bounded(k, rows, rest),
        Laws.codec_packed_column_hole_bound(rows, column, Laws.codec_catalog_mask_height(rows, bits)))

def cap_erasure(+columns: Nat, +cap: Nat, +stats: Catalog.BoardStats,
  fits: {Nat.is_le(Laws.charged(stats), cap) == True{} : Bool}) ->
  {Catalog.accepts_stats(columns, cap, stats) == Laws.uncapped(columns, stats) : Bool}:
  match stats:
    case Catalog.Stats{+common, +occupied, +total, +holes}:
      +residue = Nat.is_eq(Nat.mod(total, Catalog.cell_modulus(Nat.mod(columns, 4n))), 0n)
      %Equal.sym(Bool, Nat.is_le(holes, cap), True{}, fits) :
        {Bool.and(U32.is_zero(common), Bool.and(Solid.column_prefix(occupied), Bool.and(_, residue))) ==
          Bool.and(U32.is_zero(common), Bool.and(Solid.column_prefix(occupied), residue)) : Bool}
      {==}

def Laws.codec_catalog_saturated_cap_exact(columns, playable, rows, cap, bits, enough):
  +stats = Catalog.measure(Catalog.columns(columns, rows, bits))
  cap_erasure(columns, cap, stats, N.le_trans(Laws.charged(stats), Nat.mul(columns, Nat.sub(rows, 1n)), cap,
    Laws.codec_catalog_holes_bounded(columns, rows, bits), enough))

def forks_equal(-n: Nat, -a: Board.Table<n>, -b: Board.Table<n>, -c: Board.Table<n>, -d: Board.Table<n>,
  left: {a == c : Board.Table<n>}, right: {b == d : Board.Table<n>}) ->
  {Board.fork(n, a, b) == Board.fork(n, c, d) : Board.Table<1n+n>}:
  %left : {Board.fork(n, a, b) == Board.fork(n, _, d) : Board.Table<1n+n>}
  %right : {Board.fork(n, a, b) == Board.fork(n, a, _) : Board.Table<1n+n>}
  {==}

def Laws.codec_catalog_saturated_table_exact(columns, playable, rows, cap, remaining, prefix, enough):
  match remaining:
    case 0n:
      +key = {Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, cap} : Catalog.Key}
      Equal.cong(Bool, Board.Table<0n>, bit => Board.leaf(bit), Catalog.structural(key, prefix), Laws.without_hole_cap(key, prefix),
        Laws.codec_catalog_saturated_cap_exact(columns, playable, rows, cap, prefix, enough))
    case 1n++k:
      +key = {Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, cap} : Catalog.Key}
      +zero = {Con{False{}, prefix} : +List<Bool>}
      +one = {Con{True{}, prefix} : +List<Bool>}
      forks_equal(k, Board.build(~Catalog.Key, ~Catalog.structural, k, key, zero),
        Board.build(~Catalog.Key, ~Catalog.structural, k, key, one),
        Board.build(~Catalog.Key, ~Laws.without_hole_cap, k, key, zero),
        Board.build(~Catalog.Key, ~Laws.without_hole_cap, k, key, one),
        Laws.codec_catalog_saturated_table_exact(columns, playable, rows, cap, k, zero, enough),
        Laws.codec_catalog_saturated_table_exact(columns, playable, rows, cap, k, one, enough))

def lt_complement(+a: Nat, +b: Nat) -> {Nat.is_lt(a, b) == Bool.not(Nat.is_le(b, a)) : Bool}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+k: {==}
    case 1n+k 0n: {==}
    case 1n+k 1n+j: lt_complement(k, j)

def Laws.codec_sweep_tracks_holes_exact(rows, suffix, cap):
  lt_complement(cap, Nat.mul(1n+suffix, Nat.sub(rows, 1n)))

def true_from_not_false(+value: Bool, excluded: {Bool.not(value) == False{} : Bool}) -> {value == True{} : Bool}:
  match value:
    case True{}: {==}
    case False{}: Equal.sym(Bool, True{}, False{}, excluded)

def Laws.codec_sweep_saturated_completion_budget(rows, suffix, cap, bits, untracked):
  +limit = Nat.mul(1n+suffix, Nat.sub(rows, 1n))
  +fits = Nat.is_le(limit, cap)
  not_reversed = Equal.trans(Bool, Bool.not(fits), Nat.is_lt(cap, limit), False{},
    Equal.sym(Bool, Nat.is_lt(cap, limit), Bool.not(fits), Laws.codec_sweep_tracks_holes_exact(rows, suffix, cap)), untracked)
  N.le_trans(Laws.board_holes(1n+suffix, rows, bits), limit, cap, Laws.codec_catalog_holes_bounded(1n+suffix, rows, bits),
    true_from_not_false(fits, not_reversed))

def Laws.codec_restored_hole_budget_equiv(completion, paid, left):
  match completion paid:
    case 0n p:
      +restored = Nat.add(left, p)
      Equal.trans(Bool, Nat.is_le(0n, left), True{}, Nat.is_le(0n, restored), N.zero_le(left),
        Equal.sym(Bool, Nat.is_le(0n, restored), True{}, N.zero_le(restored)))
    case 1n++c 0n:
      Equal.cong(Nat, Bool, cap => Nat.is_le(1n+c, cap), left, Nat.add(left, 0n),
        Equal.sym(Nat, Nat.add(left, 0n), left, N.add_zero(left)))
    case 1n++c 1n++p:
      +restored = Nat.add(left, p)
      Equal.trans(Bool, Nat.is_le(Nat.sub(c, p), left), Nat.is_le(c, restored),
        Nat.is_le(1n+c, Nat.add(left, 1n+p)), Laws.codec_restored_hole_budget_equiv(c, p, left),
        Equal.cong(Nat, Bool, cap => Nat.is_le(1n+c, cap), 1n+restored, Nat.add(left, 1n+p),
          Equal.sym(Nat, Nat.add(left, 1n+p), 1n+restored, N.add_succ(left, p))))

def Laws.codec_sweep_restored_budget_exact(rows, suffix, modulus, open, common, occupied, current, left, residue, bits, untracked):
  +paid = Laws.already_paid(current)
  +budget = U32.to_nat(left)
  +full = Laws.board_holes(1n+suffix, rows, bits)
  %Equal.sym(Bool, Nat.is_le(Nat.sub(full, paid), budget), Nat.is_le(full, Nat.add(budget, paid)),
    Laws.codec_restored_hole_budget_equiv(full, paid, budget)) : {_ == True{} : Bool}
  Laws.codec_sweep_saturated_completion_budget(rows, suffix, Nat.add(budget, paid), bits, untracked)
