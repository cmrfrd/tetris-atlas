import Base
import ./Arithmetic.bend as N
import ./Bits.bend as Bits
import ./CodecConvolution.bend as Conv
import ./CodecDigits.bend as Digits
import ./CodecFactorOrder.bend as FactorOrder
import ./CodecFreeRows.bend as FreeProof
import ./CodecHoleBound.bend as HoleBound
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecPacked.bend as PackedProof
import ./CodecPackedLaws.bend as Packed
import ./Count.bend as Count
import ./Equality.bend as E
import ./Height.bend as Height
import ./OccupancyDrop.bend as Drop
import ./PotentialCount.bend as Order
import ./CodecQuery.bend as Query
import ./CodecWide.bend as Division
import ./CodecPrefixChargeLaws.bend as Laws
import ./Support.bend as Support
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/Game.bend as Game

def Laws.codec_residual_split_remaining_exact(quota, suffix, after, fits):
  Packed.codec_packed_links_exact(quota, after, suffix, fits)

def Laws.codec_residual_split_reconstructs(quota, length):
  Division.division_exact(quota, length)

def Laws.codec_residual_split_offset_fits(quota, length):
  Division.division_remainder_fits(quota, length)

def catalog_columns_fit(+columns: Nat, +playable: Nat, +rows: Nat, holes: Nat,
  valid: {Catalog.valid(Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, holes}) == True{} : Bool}) ->
  {Nat.is_le(columns, 14n) == True{} : Bool}:
  +rows_fit = Bool.and(Nat.is_le(2n, rows), Bool.and(Nat.is_le(rows, playable), Nat.is_le(playable, 28n)))
  +width_fit = Nat.is_le(columns, 14n)
  E.and_left(width_fit, rows_fit, E.and_right(Nat.is_le(1n, columns), Bool.and(width_fit, rows_fit), valid))

def Laws.codec_residual_catalog_suffix_bounded(key, after_cell, valid, fits):
  match key:
    case Catalog.CodecKey{Catalog.Dimensions{0n, playable}, rows, holes}:
      Empty.absurd({Nat.is_le(Nat.div(after_cell, rows), 13n) == True{} : Bool}, N.false_true(fits))
    case Catalog.CodecKey{Catalog.Dimensions{1n+columns, playable}, 0n, holes}:
      Empty.absurd({Nat.is_le(Nat.div(after_cell, 0n), 13n) == True{} : Bool},
        N.false_true(FreeProof.replace_limit(1n+after_cell, Nat.mul(1n+columns, 0n), 0n, Conv.mul_zero(1n+columns), fits)))
    case Catalog.CodecKey{Catalog.Dimensions{1n++columns, playable}, 1n++rows, holes}:
      +base = {1n+rows : Nat}
      +tail = Nat.div.go(Residual.split_remaining(base, after_cell))
      N.le_trans(tail, columns, 13n,
        Digits.bounded_quotient(base, columns, after_cell, Residual.split_remaining(base, after_cell),
          Laws.codec_residual_split_reconstructs(rows, after_cell), fits),
        catalog_columns_fit(1n+columns, playable, base, holes, valid))

def Laws.codec_residual_previous_split_exact(quota, length):
  FactorOrder.division_previous(quota, length)

def Laws.codec_residual_closes_column_exact(quota, suffix, after, fits):
  +rows = {1n+quota : Nat}
  +cells = Nat.add(Nat.mul(suffix, rows), after)
  Equal.cong(Nat & Nat, Bool, parts => Nat.is_eq(Nat.mod.go(parts), 0n),
    Residual.split_remaining(rows, cells), (suffix, after), Laws.codec_residual_split_remaining_exact(quota, suffix, after, fits))

def empty_pending_within_open(+open: Nat) -> {Nat.is_le(Sweep.column_pending_empty(open), open) == True{} : Bool}:
  match open:
    case 0n: {==}
    case 1n+k: N.le_step(k, k, N.le_refl(k))

def Laws.codec_column_pending_holes_bounded(open, started, tail):
  match open started tail:
    case 0n False{} WNil{}: {==}
    case 0n True{} WNil{}: {==}
    case 1n++k True{} WCon{False{}, rest}: Laws.codec_column_pending_holes_bounded(k, True{}, rest)
    case 1n++k True{} WCon{True{}, +rest}:
      N.le_step(Laws.prefix_debit(k, True{}, rest), k, Laws.codec_column_pending_holes_bounded(k, True{}, rest))
    case 1n++k False{} WCon{True{}, rest}: Laws.codec_column_pending_holes_bounded(k, True{}, rest)
    case 1n++k False{} WCon{False{}, +rest}:
      N.le_trans(Laws.prefix_debit(k, False{}, rest), Sweep.column_pending_empty(k), k,
        Laws.codec_column_pending_holes_bounded(k, False{}, rest), empty_pending_within_open(k))

def Laws.codec_column_started_bound_attained(open):
  match open:
    case 0n: {==}
    case 1n++k:
      Equal.cong(Nat, Nat, n => 1n+n, Laws.prefix_debit(k, True{}, Word.zero(k)), k,
        Laws.codec_column_started_bound_attained(k))

def Laws.codec_column_empty_bound_attained(after_top):
  Laws.codec_column_started_bound_attained(after_top)

def Laws.codec_sweep_pending_cutoff_exact(rows, suffix, open, started, left):
  HoleBound.lt_complement(left, Sweep.pending_holes(rows, suffix, open, started))

def Laws.codec_sweep_pending_completion_budget(rows, suffix, open, started, left, tail, bits, untracked):
  +first = Laws.prefix_debit(open, started, tail)
  +after = Bound.board_holes(suffix, rows, bits)
  +first_bound = Sweep.column_pending(open, started)
  +after_bound = Nat.mul(suffix, Nat.sub(rows, 1n))
  +limit = Sweep.pending_holes(rows, suffix, open, started)
  +fits = Nat.is_le(limit, left)
  not_less = Equal.trans(Bool, Bool.not(fits), Sweep.tracks_pending_holes(rows, suffix, open, started, left), False{},
    Equal.sym(Bool, Sweep.tracks_pending_holes(rows, suffix, open, started, left), Bool.not(fits),
      Laws.codec_sweep_pending_cutoff_exact(rows, suffix, open, started, left)), untracked)
  N.le_trans(Nat.add(first, after), limit, left,
    Order.add_both(first, first_bound, after, after_bound, Laws.codec_column_pending_holes_bounded(open, started, tail),
      Bound.codec_catalog_holes_bounded(suffix, rows, bits)), HoleBound.true_from_not_false(fits, not_less))

def shift_into_pad(+n: Nat, +word: Word(n), +bit: Bool) ->
  {Word.shl.put(1n+n, bit, Word.shr.pad(n, word)) == WCon{bit, word} : Word(1n+n)}:
  match n word:
    case 0n WNil{}: {==}
    case 1n++k WCon{+head, +tail}:
      Equal.cong(Word(1n+k), Word(2n+k), rest => WCon{bit, rest},
        Word.shl.put(1n+k, head, Word.shr.pad(k, tail)), WCon{head, tail}, shift_into_pad(k, tail, head))

def or_zero_right(+n: Nat, +word: Word(n)) -> {Word.or(n, word, Word.zero(n)) == word : Word(n)}:
  match n word:
    case 0n WNil{}: {==}
    case 1n++k WCon{False{}, +tail}:
      Equal.cong(Word(k), Word(1n+k), rest => WCon{False{}, rest}, Word.or(k, tail, Word.zero(k)), tail, or_zero_right(k, tail))
    case 1n++k WCon{True{}, +tail}:
      Equal.cong(Word(k), Word(1n+k), rest => WCon{True{}, rest}, Word.or(k, tail, Word.zero(k)), tail, or_zero_right(k, tail))

def Laws.codec_residual_append_bits_exact(bit, lower):
  match bit lower:
    case False{} WCon{+head, +tail}:
      +lower = {WCon{head, tail} : Word(31n)}
      Equal.cong(Word(32n), U32, w => U32{w}, Word.shl.put(32n, False{}, Word.shr.pad(31n, lower)),
        WCon{False{}, lower}, shift_into_pad(31n, lower, False{}))
    case True{} WCon{+head, +tail}:
      +lower = {WCon{head, tail} : Word(31n)}
      +shifted = Word.shl.put(31n, head, Word.shr.pad(30n, tail))
      %Equal.sym(Word(31n), Word.or(31n, shifted, Word.zero(31n)), shifted, or_zero_right(31n, shifted)) :
        {U32{WCon{True{}, _}} == U32{WCon{True{}, lower}} : U32}
      Equal.cong(Word(32n), U32, w => U32{w}, Word.shl.put(32n, True{}, Word.shr.pad(31n, lower)),
        WCon{True{}, lower}, shift_into_pad(31n, lower, True{}))

def pad_height_one(+n: Nat, +word: Word(n)) ->
  {Cells.height(1n+n, Word.shr.pad(n, word)) == Cells.height(n, word) : Nat}:
  match n word:
    case 0n WNil{}: {==}
    case 1n++k WCon{+head, +tail}:
      Equal.cong(Nat, Nat, h => Cells.height_cons(head, h), Cells.height(1n+k, Word.shr.pad(k, tail)), Cells.height(k, tail),
        pad_height_one(k, tail))

def lower_bits(n: Nat, word: Word(1n+n)) -> Word(n):
  match n word:
    case 0n WCon{head, tail}: WNil{}
    case 1n+k WCon{head, tail}: WCon{head, lower_bits(k, tail)}

def pad_exact(+n: Nat, +word: Word(1n+n), fits: {Nat.is_le(Cells.height(1n+n, word), n) == True{} : Bool}) ->
  {Word.shr.pad(n, lower_bits(n, word)) == word : Word(1n+n)}:
  match n word:
    case 0n WCon{False{}, WNil{}}: {==}
    case 0n WCon{True{}, WNil{}}: Empty.absurd({WCon{False{}, WNil{}} == WCon{True{}, WNil{}} : Word(1n)}, N.false_true(fits))
    case 1n++k WCon{+head, +tail}:
      Equal.cong(Word(1n+k), Word(2n+k), rest => WCon{head, rest}, Word.shr.pad(k, lower_bits(k, tail)), tail,
        pad_exact(k, tail, Support.tail_bound(head, Cells.height(1n+k, tail), k, fits)))

def bounded_pad(+word: Word(32n), fits: {Nat.is_le(Game.height(U32{word}), 31n) == True{} : Bool}) ->
  {U32{Word.shr.pad(31n, lower_bits(31n, word))} == U32{word} : U32}:
  Equal.cong(Word(32n), U32, w => U32{w}, Word.shr.pad(31n, lower_bits(31n, word)), word,
    pad_exact(31n, word, N.le_left(Game.height(U32{word}), Cells.height(32n, word), 31n, Height.exact(U32{word}), fits)))

def height_cons_presence(+bit: Bool, +height: Nat) ->
  {Bool.or(bit, Nat.is_lt(0n, height)) == Nat.is_lt(0n, Cells.height_cons(bit, height)) : Bool}:
  match bit height:
    case False{} 0n: {==}
    case True{} 0n: {==}
    case False{} 1n+k: {==}
    case True{} 1n+k: {==}

def presence_height(+n: Nat, +word: Word(n)) ->
  {Bits.nonzero(n, word) == Nat.is_lt(0n, Cells.height(n, word)) : Bool}:
  match n word:
    case 0n WNil{}: {==}
    case 1n++k WCon{+head, +tail}:
      +height = Cells.height(k, tail)
      Equal.trans(Bool, Bool.or(head, Bits.nonzero(k, tail)), Bool.or(head, Nat.is_lt(0n, height)),
        Nat.is_lt(0n, Cells.height_cons(head, height)),
        Equal.cong(Bool, Bool, t => Bool.or(head, t), Bits.nonzero(k, tail), Nat.is_lt(0n, height), presence_height(k, tail)),
        height_cons_presence(head, height))

def presence_padded(+lower: Word(31n)) ->
  {U32.is_ne(U32{Word.shr.pad(31n, lower)}, 0) == Bits.nonzero(31n, lower) : Bool}:
  +word = Word.shr.pad(31n, lower)
  +big = Cells.height(32n, word)
  +small = Cells.height(31n, lower)
  %Equal.sym(Bool, U32.is_ne(U32{word}, 0), Bits.nonzero(32n, word), Bits.u32_nonzero(word)) : {_ == Bits.nonzero(31n, lower) : Bool}
  %Equal.sym(Bool, Bits.nonzero(32n, word), Nat.is_lt(0n, big), presence_height(32n, word)) : {_ == Bits.nonzero(31n, lower) : Bool}
  %Equal.sym(Bool, Bits.nonzero(31n, lower), Nat.is_lt(0n, small), presence_height(31n, lower)) : {Nat.is_lt(0n, big) == _ : Bool}
  Equal.cong(Nat, Bool, h => Nat.is_lt(0n, h), big, small, pad_height_one(31n, lower))

def count_cons_bound(bit: Bool, +count: Nat, +height: Nat, fits: {Nat.is_le(count, height) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(Cells.weight(bit), count), Cells.height_cons(bit, height)) == True{} : Bool}:
  match bit height:
    case False{} 0n: fits
    case True{} 0n: fits
    case False{} 1n++k: N.le_step(count, 1n+k, fits)
    case True{} 1n+k: fits

def count_height_bound(+n: Nat, +word: Word(n)) -> {Nat.is_le(Cells.count(n, word), Cells.height(n, word)) == True{} : Bool}:
  match n word:
    case 0n WNil{}: {==}
    case 1n++k WCon{False{}, +tail}:
      count_cons_bound(False{}, Cells.count(k, tail), Cells.height(k, tail), count_height_bound(k, tail))
    case 1n++k WCon{True{}, +tail}:
      count_cons_bound(True{}, Cells.count(k, tail), Cells.height(k, tail), count_height_bound(k, tail))

def sub_succ(+height: Nat, +count: Nat, fits: {Nat.is_le(count, height) == True{} : Bool}) ->
  {Nat.sub(1n+height, count) == 1n+Nat.sub(height, count) : Nat}:
  match height count:
    case 0n 0n: {==}
    case 0n 1n+k: Empty.absurd({0n == 1n : Nat}, N.false_true(fits))
    case 1n+h 0n: {==}
    case 1n+h 1n+k: sub_succ(h, k, fits)

def word_charge(+n: Nat, +word: Word(n)) -> Nat:
  Nat.sub(Cells.height(n, word), Cells.count(n, word))

def measure_step(bit: Bool, +height: Nat, +count: Nat, fits: {Nat.is_le(count, height) == True{} : Bool}) ->
  {Nat.sub(Cells.height_cons(bit, height), Nat.add(Cells.weight(bit), count)) ==
    Nat.add(Laws.debit(Nat.is_lt(0n, height), bit), Nat.sub(height, count)) : Nat}:
  match bit height:
    case False{} 0n: {==}
    case True{} 0n: {==}
    case False{} 1n++k: sub_succ(1n+k, count, fits)
    case True{} 1n+k: {==}

def word_charge_step(bit: Bool, +n: Nat, +word: Word(n)) ->
  {word_charge(1n+n, WCon{bit, word}) == Nat.add(Laws.debit(Bits.nonzero(n, word), bit), word_charge(n, word)) : Nat}:
  match bit:
    case False{}:
      %Equal.sym(Bool, Bits.nonzero(n, word), Nat.is_lt(0n, Cells.height(n, word)), presence_height(n, word)) :
        {word_charge(1n+n, WCon{False{}, word}) == Nat.add(Laws.debit(_, False{}), word_charge(n, word)) : Nat}
      measure_step(False{}, Cells.height(n, word), Cells.count(n, word), count_height_bound(n, word))
    case True{}:
      %Equal.sym(Bool, Bits.nonzero(n, word), Nat.is_lt(0n, Cells.height(n, word)), presence_height(n, word)) :
        {word_charge(1n+n, WCon{True{}, word}) == Nat.add(Laws.debit(_, True{}), word_charge(n, word)) : Nat}
      measure_step(True{}, Cells.height(n, word), Cells.count(n, word), count_height_bound(n, word))

def packed_to_word(+word: Word(32n)) -> {Bound.packed_holes(U32{word}) == word_charge(32n, word) : Nat}:
  Equal.cong(Nat, Nat, h => Nat.sub(h, Cells.count(32n, word)), Game.height(U32{word}), Cells.height(32n, word), Height.exact(U32{word}))

def subtract_equal(-a: Nat, -b: Nat, -c: Nat, -d: Nat, height: {a == c : Nat}, count: {b == d : Nat}) ->
  {Nat.sub(a, b) == Nat.sub(c, d) : Nat}:
  %height : {Nat.sub(a, b) == Nat.sub(_, d) : Nat}
  %count : {Nat.sub(a, b) == Nat.sub(a, _) : Nat}
  {==}

def padded_charge(+lower: Word(31n)) ->
  {Bound.packed_holes(U32{Word.shr.pad(31n, lower)}) == word_charge(31n, lower) : Nat}:
  +wide = Word.shr.pad(31n, lower)
  Equal.trans(Nat, Bound.packed_holes(U32{wide}), word_charge(32n, wide), word_charge(31n, lower), packed_to_word(wide),
    subtract_equal(Cells.height(32n, wide), Cells.count(32n, wide), Cells.height(31n, lower), Cells.count(31n, lower),
      pad_height_one(31n, lower), Count.count_pad(31n, lower)))

def charge_step(bit: Bool, +current: U32) -> Type:
  {Bound.packed_holes(Residual.append_cell(bit, current)) ==
    Nat.add(Laws.debit(U32.is_ne(current, 0), bit), Bound.packed_holes(current)) : Nat}

def charge_padded(+bit: Bool, +lower: Word(31n)) ->
  charge_step(bit, U32{Word.shr.pad(31n, lower)}):
  +current = {U32{Word.shr.pad(31n, lower)} : U32}
  +packed = {U32{WCon{bit, lower}} : U32}
  %Equal.sym(U32, Residual.append_cell(bit, current), packed, Laws.codec_residual_append_bits_exact(bit, lower)) :
    {Bound.packed_holes(_) == Nat.add(Laws.debit(U32.is_ne(current, 0), bit), Bound.packed_holes(current)) : Nat}
  %Equal.sym(Bool, U32.is_ne(current, 0), Bits.nonzero(31n, lower), presence_padded(lower)) :
    {Bound.packed_holes(packed) == Nat.add(Laws.debit(_, bit), Bound.packed_holes(current)) : Nat}
  %Equal.sym(Nat, Bound.packed_holes(current), word_charge(31n, lower), padded_charge(lower)) : {Bound.packed_holes(packed) == Nat.add(Laws.debit(Bits.nonzero(31n, lower), bit), _) : Nat}
  Equal.trans(Nat, Bound.packed_holes(packed), word_charge(32n, WCon{bit, lower}),
    Nat.add(Laws.debit(Bits.nonzero(31n, lower), bit), word_charge(31n, lower)),
    packed_to_word(WCon{bit, lower}), word_charge_step(bit, 31n, lower))

def Laws.codec_residual_append_charge_exact(bit, current, fits):
  match current:
    case U32{+word}:
      %bounded_pad(word, fits) : charge_step(bit, _)
      charge_padded(bit, lower_bits(31n, word))

def presence_step(+bit: Bool, +current: U32) -> Type:
  {U32.is_ne(Residual.append_cell(bit, current), 0) == Bool.or(bit, U32.is_ne(current, 0)) : Bool}

def presence_after_pad(+bit: Bool, +lower: Word(31n)) -> presence_step(bit, U32{Word.shr.pad(31n, lower)}):
  +current = {U32{Word.shr.pad(31n, lower)} : U32}
  +packed = {U32{WCon{bit, lower}} : U32}
  %Equal.sym(U32, Residual.append_cell(bit, current), packed, Laws.codec_residual_append_bits_exact(bit, lower)) :
    {U32.is_ne(_, 0) == Bool.or(bit, U32.is_ne(current, 0)) : Bool}
  %Equal.sym(Bool, U32.is_ne(current, 0), Bits.nonzero(31n, lower), presence_padded(lower)) : {U32.is_ne(packed, 0) == Bool.or(bit, _) : Bool}
  Bits.u32_nonzero(WCon{bit, lower})

def append_presence(bit: Bool, +current: U32, fits: {Nat.is_le(Game.height(current), 31n) == True{} : Bool}) ->
  presence_step(bit, current):
  match current:
    case U32{+word}:
      %bounded_pad(word, fits) : presence_step(bit, _)
      presence_after_pad(bit, lower_bits(31n, word))

def lift_height(+old: U32, +new: U32,
  legal: {Nat.is_le(Cells.column_height(new), 1n+Cells.column_height(old)) == True{} : Bool}) ->
  {Nat.is_le(Game.height(new), 1n+Game.height(old)) == True{} : Bool}:
  %Equal.sym(Nat, Game.height(new), Cells.column_height(new), Height.exact(new)) : {Nat.is_le(_, 1n+Game.height(old)) == True{} : Bool}
  %Equal.sym(Nat, Game.height(old), Cells.column_height(old), Height.exact(old)) :
    {Nat.is_le(Cells.column_height(new), 1n+_) == True{} : Bool}
  legal

def or_one_comm(+shifted: U32) -> {U32.or(shifted, 1) == U32.or(1, shifted) : U32}:
  match shifted:
    case U32{+word}:
      +one = {WCon{True{}, Word.zero(31n)} : Word(32n)}
      Equal.cong(Word(32n), U32, w => U32{w}, Word.or(32n, word, one), Word.or(32n, one, word),
        Drop.or_comm(32n, word, one))

def append_grows_by_at_most_one(+bit: Bool, +column: U32) ->
  {Nat.is_le(Game.height(Residual.append_cell(bit, column)), 1n+Game.height(column)) == True{} : Bool}:
  match bit:
    case False{}: lift_height(column, Residual.append_cell(False{}, column), HoleBound.push_zero(column))
    case True{}:
      +shift = U32.shln(column, 1n)
      %Equal.sym(U32, U32.or(shift, 1), U32.or(1, shift), or_one_comm(shift)) :
        {Nat.is_le(Game.height(_), 1n+Game.height(column)) == True{} : Bool}
      lift_height(column, U32.or(1, shift), HoleBound.push_one(column))

def can_append(+height: Nat, +tail: Nat, fits: {Nat.is_le(Nat.add(height, 1n+tail), 32n) == True{} : Bool}) ->
  {Nat.is_le(height, 31n) == True{} : Bool}:
  N.le_sub(1n, 32n, height,
    N.le_trans(Nat.add(height, 1n), Nat.add(height, 1n+tail), 32n, Order.add_left(height, 1n, 1n+tail, N.zero_le(tail)), fits))

def fits_after(+bit: Bool, +current: U32, +tail: Nat,
  fits: {Nat.is_le(Nat.add(Game.height(current), 1n+tail), 32n) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(Game.height(Residual.append_cell(bit, current)), tail), 32n) == True{} : Bool}:
  +height = Game.height(current)
  +next = Game.height(Residual.append_cell(bit, current))
  +old = Nat.add(height, 1n+tail)
  +advanced = {1n+Nat.add(height, tail) : Nat}
  reduced = N.le_left(old, advanced, 32n, N.add_succ(height, tail), fits)
  N.le_trans(Nat.add(next, tail), advanced, 32n, Order.add_right(next, 1n+height, tail, append_grows_by_at_most_one(bit, current)), reduced)

def reorder_charges(+first: Nat, +tail: Nat, +old: Nat) ->
  {Nat.add(tail, Nat.add(first, old)) == Nat.add(Nat.add(first, tail), old) : Nat}:
  Equal.trans(Nat, Nat.add(tail, Nat.add(first, old)), Nat.add(first, Nat.add(tail, old)), Nat.add(Nat.add(first, tail), old),
    N.add_swap(tail, first, old),
    Equal.sym(Nat, Nat.add(Nat.add(first, tail), old), Nat.add(first, Nat.add(tail, old)), N.add_assoc(first, tail, old)))

def Laws.codec_residual_prefix_charge_history(n, start, prefix, fits):
  match n prefix:
    case 0n WNil{}: {==}
    case 1n++k WCon{+bit, +tail}:
      +next = Residual.append_cell(bit, start)
      +start_charge = Bound.packed_holes(start)
      +next_charge = Bound.packed_holes(next)
      +start_has_cell = U32.is_ne(start, 0)
      +next_has_cell = U32.is_ne(next, 0)
      +expected_bit = Bool.or(bit, start_has_cell)
      +first_debit = Laws.debit(start_has_cell, bit)
      +tail_debit = Laws.prefix_debit(k, expected_bit, tail)
      +packed_debit = Laws.prefix_debit(k, next_has_cell, tail)
      +packed = Bound.packed_holes(Laws.pack_prefix(k, next, tail))
      +target = Nat.add(Nat.add(first_debit, tail_debit), start_charge)
      +room = can_append(Game.height(start), k, fits)
      Equal.trans(Nat, packed, Nat.add(packed_debit, next_charge), target,
        Laws.codec_residual_prefix_charge_history(k, next, tail, fits_after(bit, start, k, fits)),
        Equal.trans(Nat, Nat.add(packed_debit, next_charge), Nat.add(tail_debit, Nat.add(first_debit, start_charge)), target,
          Query.sum_exact(packed_debit, next_charge, tail_debit, Nat.add(first_debit, start_charge),
            Equal.cong(Bool, Nat, present => Laws.prefix_debit(k, present, tail), next_has_cell, expected_bit, append_presence(bit, start, room)),
            Laws.codec_residual_append_charge_exact(bit, start, room)),
          reorder_charges(first_debit, tail_debit, start_charge)))

def Laws.codec_restored_prefix_charge_exact(n, prefix, rows, suffix, modulus, open, common, occupied, left, residue, fits):
  Equal.cong(Nat, Nat, paid => Nat.add(U32.to_nat(left), paid), Bound.packed_holes(Laws.pack_prefix(n, 0, prefix)),
    Laws.prefix_debit(n, False{}, prefix),
    Equal.trans(Nat, Bound.packed_holes(Laws.pack_prefix(n, 0, prefix)), Nat.add(Laws.prefix_debit(n, False{}, prefix), 0n),
      Laws.prefix_debit(n, False{}, prefix), Laws.codec_residual_prefix_charge_history(n, 0, prefix, fits),
      N.add_zero(Laws.prefix_debit(n, False{}, prefix))))

def adc_preserves(+n: Nat, +word: Word(n)) ->
  {Word.adc(n, word, Word.zero(n), True{}, True{}) == word : Word(n)}:
  match n word:
    case 0n WNil{}: {==}
    case 1n++k WCon{False{}, +tail}:
      Equal.cong(Word(k), Word(1n+k), rest => WCon{False{}, rest},
        Word.adc(k, tail, Word.zero(k), True{}, True{}), tail, adc_preserves(k, tail))
    case 1n++k WCon{True{}, +tail}:
      Equal.cong(Word(k), Word(1n+k), rest => WCon{True{}, rest},
        Word.adc(k, tail, Word.zero(k), True{}, True{}), tail, adc_preserves(k, tail))

def adc_debits(+n: Nat, +word: Word(n), present: {Bits.nonzero(n, word) == True{} : Bool}) ->
  {1n+Word.to_nat(n, Word.adc(n, word, Word.zero(n), True{}, False{})) == Word.to_nat(n, word) : Nat}:
  match n word:
    case 0n WNil{}: Empty.absurd({1n == 0n : Nat}, N.false_true(present))
    case 1n++k WCon{False{}, +tail}:
      Equal.cong(Nat, Nat, Nat.double, 1n+Word.to_nat(k, Word.adc(k, tail, Word.zero(k), True{}, False{})),
        Word.to_nat(k, tail), adc_debits(k, tail, present))
    case 1n++k WCon{True{}, +tail}:
      Equal.cong(Word(k), Nat, w => 1n+Nat.double(Word.to_nat(k, w)),
        Word.adc(k, tail, Word.zero(k), True{}, True{}), tail, adc_preserves(k, tail))

def nonzero_flag(+word: Word(32n), present: {U32.is_zero(U32{word}) == False{} : Bool}) ->
  {Bits.nonzero(32n, word) == True{} : Bool}:
  Equal.trans(Bool, Bits.nonzero(32n, word), U32.is_ne(U32{word}, 0), True{},
    Equal.sym(Bool, U32.is_ne(U32{word}, 0), Bits.nonzero(32n, word), Bits.u32_nonzero(word)),
    Equal.cong(Bool, Bool, Bool.not, U32.is_zero(U32{word}), False{}, present))

def debit_u32(+left: U32, present: {U32.is_zero(left) == False{} : Bool}) ->
  {1n+U32.to_nat(U32.sub(left, 1)) == U32.to_nat(left) : Nat}:
  match left:
    case U32{WCon{False{}, +tail}}:
      +word = {WCon{False{}, tail} : Word(32n)}
      adc_debits(32n, word, nonzero_flag(word, present))
    case U32{WCon{True{}, +tail}}:
      +word = {WCon{True{}, tail} : Word(32n)}
      adc_debits(32n, word, nonzero_flag(word, present))

def nat_from_empty_word(+n: Nat, +word: Word(n), empty: {Bits.nonzero(n, word) == False{} : Bool}) ->
  {Word.to_nat(n, word) == 0n : Nat}:
  match n word:
    case 0n WNil{}: {==}
    case 1n++k WCon{False{}, +tail}:
      Equal.cong(Nat, Nat, Nat.double, Word.to_nat(k, tail), 0n, nat_from_empty_word(k, tail, empty))
    case 1n++k WCon{True{}, +tail}:
      Empty.absurd({1n+Nat.double(Word.to_nat(k, tail)) == 0n : Nat}, N.false_true(Equal.sym(Bool, True{}, False{}, empty)))

def empty_u32(+left: U32, empty: {U32.is_zero(left) == True{} : Bool}) -> {U32.to_nat(left) == 0n : Nat}:
  match left:
    case U32{+word}:
      nat_from_empty_word(32n, word, Equal.trans(Bool, Bits.nonzero(32n, word), U32.is_ne(U32{word}, 0), False{},
        Equal.sym(Bool, U32.is_ne(U32{word}, 0), Bits.nonzero(32n, word), Bits.u32_nonzero(word)),
        Equal.cong(Bool, Bool, Bool.not, U32.is_zero(U32{word}), True{}, empty)))

def completed_budget(close: Bool, common: U32, occupied: U32, current: U32, +left: U32, residue: U32) ->
  {Laws.budget_reading(Residual.complete_column(close, common, occupied, current, left, residue)) == Some{U32.to_nat(left)} :
    Maybe<&2, Nat>}:
  match close:
    case False{}: {==}
    case True{}: {==}

def pay_zero(+left: Nat) -> {Laws.pay(0n, left) == Some{left} : Maybe<&2, Nat>}:
  match left:
    case 0n: {==}
    case 1n+k: {==}

def pay_one(+left: Nat) -> {Laws.pay(1n, 1n+left) == Some{left} : Maybe<&2, Nat>}:
  match left:
    case 0n: {==}
    case 1n+k: {==}

def zero_budget(occupied: Bool, empty: Bool, +close: Bool, +common: U32, +seen: U32, +current: U32, +left: U32, +residue: U32,
  flag: {U32.is_zero(left) == empty : Bool}) ->
  {Laws.budget_reading(Residual.place_zero(occupied, empty, close, common, seen, current, left, residue)) ==
    Laws.pay(Laws.debit(occupied, False{}), U32.to_nat(left)) : Maybe<&2, Nat>}:
  match occupied empty:
    case False{} _:
      +budget = U32.to_nat(left)
      Equal.trans(Maybe<&2, Nat>,
        Laws.budget_reading(Residual.complete_column(close, common, seen, Residual.append_cell(False{}, current), left, residue)),
        Some{budget}, Laws.pay(0n, budget), completed_budget(close, common, seen, Residual.append_cell(False{}, current), left, residue),
        Equal.sym(Maybe<&2, Nat>, Laws.pay(0n, budget), Some{budget}, pay_zero(budget)))
    case True{} True{}:
      %Equal.sym(Nat, U32.to_nat(left), 0n, empty_u32(left, flag)) : {None{} == Laws.pay(1n, _) : Maybe<&2, Nat>}
      {==}
    case True{} False{}:
      +decreased = U32.sub(left, 1)
      +budget = U32.to_nat(decreased)
      %debit_u32(left, flag) :
        {Laws.budget_reading(Residual.complete_column(close, common, seen, Residual.append_cell(False{}, current), decreased, residue)) ==
          Laws.pay(1n, _) : Maybe<&2, Nat>}
      Equal.trans(Maybe<&2, Nat>,
        Laws.budget_reading(Residual.complete_column(close, common, seen, Residual.append_cell(False{}, current), decreased, residue)),
        Some{budget}, Laws.pay(1n, 1n+budget),
        completed_budget(close, common, seen, Residual.append_cell(False{}, current), decreased, residue),
        Equal.sym(Maybe<&2, Nat>, Laws.pay(1n, 1n+budget), Some{budget}, pay_one(budget)))

def true_debit_free(occupied: Bool) -> {Laws.debit(occupied, True{}) == 0n : Nat}:
  match occupied:
    case False{}: {==}
    case True{}: {==}

def Laws.codec_residual_step_budget_exact(rows, modulus, remaining, common, occupied, current, left, residue, bit):
  match bit:
    case False{}:
      zero_budget(U32.is_ne(current, 0), U32.is_zero(left), Nat.is_eq(Nat.mod(remaining, rows), 0n),
        common, occupied, current, left, residue, {==})
    case True{}:
      +close = Nat.is_eq(Nat.mod(remaining, rows), 0n)
      +next = Residual.append_cell(True{}, current)
      +r = Residual.one_residue(residue, modulus)
      +budget = U32.to_nat(left)
      %Equal.sym(Nat, Laws.debit(U32.is_ne(current, 0), True{}), 0n, true_debit_free(U32.is_ne(current, 0))) :
        {Laws.budget_reading(Residual.complete_column(close, common, occupied, next, left, r)) == Laws.pay(_, budget) : Maybe<&2, Nat>}
      Equal.trans(Maybe<&2, Nat>, Laws.budget_reading(Residual.complete_column(close, common, occupied, next, left, r)),
        Some{budget}, Laws.pay(0n, budget), completed_budget(close, common, occupied, next, left, r),
        Equal.sym(Maybe<&2, Nat>, Laws.pay(0n, budget), Some{budget}, pay_zero(budget)))

def restore_projection(close: Bool, packed_charge: Nat, paid: Maybe<&2, Nat>) -> Maybe<&2, Nat>:
  match close paid:
    case _ None{}: None{}
    case True{} Some{left}: Some{left}
    case False{} Some{left}: Some{Nat.add(left, packed_charge)}

def completed_restore(close: Bool, common: U32, occupied: U32, +current: U32, +left: U32, residue: U32) ->
  {Laws.restored_reading(Residual.complete_column(close, common, occupied, current, left, residue)) ==
    restore_projection(close, Bound.packed_holes(current),
      Laws.budget_reading(Residual.complete_column(close, common, occupied, current, left, residue))) : Maybe<&2, Nat>}:
  match close:
    case False{}: {==}
    case True{}:
      +budget = U32.to_nat(left)
      Equal.cong(Nat, Maybe<&2, Nat>, value => Some{value}, Nat.add(budget, 0n), budget, N.add_zero(budget))

def zero_restore(occupied: Bool, empty: Bool, +close: Bool, +common: U32, +seen: U32, +current: U32, +left: U32, +residue: U32) ->
  {Laws.restored_reading(Residual.place_zero(occupied, empty, close, common, seen, current, left, residue)) ==
    restore_projection(close, Bound.packed_holes(Residual.append_cell(False{}, current)),
      Laws.budget_reading(Residual.place_zero(occupied, empty, close, common, seen, current, left, residue))) : Maybe<&2, Nat>}:
  match occupied empty:
    case False{} _: completed_restore(close, common, seen, Residual.append_cell(False{}, current), left, residue)
    case True{} True{}:
      match close:
        case False{}: {==}
        case True{}: {==}
    case True{} False{}:
      completed_restore(close, common, seen, Residual.append_cell(False{}, current), U32.sub(left, 1), residue)

def restored_projection_exact(+rows: Nat, +modulus: U32, +remaining: Nat, +common: U32, +occupied: U32,
  +current: U32, +left: U32, +residue: U32, +bit: Bool) ->
  {Laws.restored_reading(Residual.step(Residual.Rules{rows, modulus}, remaining,
      Residual.Live{common, occupied, current, left, residue}, bit)) ==
    restore_projection(Nat.is_eq(Nat.mod(remaining, rows), 0n), Bound.packed_holes(Residual.append_cell(bit, current)),
      Laws.budget_reading(Residual.step(Residual.Rules{rows, modulus}, remaining,
        Residual.Live{common, occupied, current, left, residue}, bit))) : Maybe<&2, Nat>}:
  match bit:
    case False{}:
      zero_restore(U32.is_ne(current, 0), U32.is_zero(left), Nat.is_eq(Nat.mod(remaining, rows), 0n),
        common, occupied, current, left, residue)
    case True{}:
      completed_restore(Nat.is_eq(Nat.mod(remaining, rows), 0n), common, occupied,
        Residual.append_cell(True{}, current), left, Residual.one_residue(residue, modulus))

def charge_balance(+left: Nat, +spent: Nat, paid: {Nat.is_le(spent, left) == True{} : Bool}) ->
  {Nat.add(Nat.sub(left, spent), spent) == left : Nat}:
  match left spent:
    case 0n 0n: {==}
    case 0n 1n+p: Empty.absurd({Nat.add(0n, 1n+p) == 0n : Nat}, N.false_true(paid))
    case 1n+k 0n: N.add_zero(1n+k)
    case 1n++k 1n++p:
      +rest = Nat.sub(k, p)
      Equal.trans(Nat, Nat.add(rest, 1n+p), 1n+Nat.add(rest, p), 1n+k, N.add_succ(rest, p),
        Equal.cong(Nat, Nat, n => 1n+n, Nat.add(rest, p), k, charge_balance(k, p, paid)))

def restore_payment(close: Bool, enough: Bool, +budget: Nat, +spent: Nat, +prefix_charge: Nat,
  ok: {Nat.is_le(spent, budget) == enough : Bool}) ->
  {restore_projection(close, Nat.add(spent, prefix_charge), Laws.pay_if(enough, spent, budget)) ==
    Laws.carry_budget(close, Nat.add(budget, prefix_charge), Laws.pay_if(enough, spent, budget)) : Maybe<&2, Nat>}:
  match close enough:
    case True{} False{}: {==}
    case True{} True{}: {==}
    case False{} False{}: {==}
    case False{} True{}:
      +after = Nat.sub(budget, spent)
      +balance = Nat.add(after, spent)
      Equal.cong(Nat, Maybe<&2, Nat>, n => Some{n}, Nat.add(after, Nat.add(spent, prefix_charge)), Nat.add(budget, prefix_charge),
        Equal.trans(Nat, Nat.add(after, Nat.add(spent, prefix_charge)), Nat.add(balance, prefix_charge), Nat.add(budget, prefix_charge),
          Equal.sym(Nat, Nat.add(balance, prefix_charge), Nat.add(after, Nat.add(spent, prefix_charge)), N.add_assoc(after, spent, prefix_charge)),
          Equal.cong(Nat, Nat, x => Nat.add(x, prefix_charge), balance, budget, charge_balance(budget, spent, ok))))

def Laws.codec_residual_restored_budget_step_exact(rows, modulus, remaining, common, occupied, current, left, residue, bit, fits):
  +close = Nat.is_eq(Nat.mod(remaining, rows), 0n)
  +before = Bound.packed_holes(current)
  +after = Bound.packed_holes(Residual.append_cell(bit, current))
  +budget = U32.to_nat(left)
  +spent = Laws.debit(U32.is_ne(current, 0), bit)
  +demand = Laws.pay(spent, budget)
  +next = Residual.step(Residual.Rules{rows, modulus}, remaining, Residual.Live{common, occupied, current, left, residue}, bit)
  +issued = Laws.budget_reading(next)
  +target = Laws.carry_budget(close, Nat.add(budget, before), demand)
  Equal.trans(Maybe<&2, Nat>, Laws.restored_reading(next), restore_projection(close, after, issued), target,
    restored_projection_exact(rows, modulus, remaining, common, occupied, current, left, residue, bit),
    Equal.trans(Maybe<&2, Nat>, restore_projection(close, after, issued), restore_projection(close, after, demand), target,
      Equal.cong(Maybe<&2, Nat>, Maybe<&2, Nat>, paid => restore_projection(close, after, paid), issued, demand,
        Laws.codec_residual_step_budget_exact(rows, modulus, remaining, common, occupied, current, left, residue, bit)),
      Equal.trans(Maybe<&2, Nat>, restore_projection(close, after, demand), restore_projection(close, Nat.add(spent, before), demand), target,
        Equal.cong(Nat, Maybe<&2, Nat>, holes => restore_projection(close, holes, demand), after, Nat.add(spent, before),
          Laws.codec_residual_append_charge_exact(bit, current, fits)),
        restore_payment(close, Nat.is_le(spent, budget), budget, spent, before, {==}))))

def completed_masks(close: Bool, +common: U32, +occupied: U32, +current: U32, +left: U32, +residue: U32) ->
  {Laws.packed_reading(Residual.complete_column(close, common, occupied, current, left, residue)) ==
    Laws.after_column(close, common, occupied, current,
      Laws.budget_reading(Residual.complete_column(close, common, occupied, current, left, residue))) : Maybe<&2, Laws.PackedColumns>}:
  match close:
    case False{}: {==}
    case True{}: {==}

def zero_masks(occupied: Bool, empty: Bool, +close: Bool, +common: U32, +seen: U32, +current: U32, +left: U32, +residue: U32) ->
  {Laws.packed_reading(Residual.place_zero(occupied, empty, close, common, seen, current, left, residue)) ==
    Laws.after_column(close, common, seen, Residual.append_cell(False{}, current),
      Laws.budget_reading(Residual.place_zero(occupied, empty, close, common, seen, current, left, residue))) :
    Maybe<&2, Laws.PackedColumns>}:
  match occupied empty:
    case False{} _: completed_masks(close, common, seen, Residual.append_cell(False{}, current), left, residue)
    case True{} True{}:
      match close:
        case False{}: {==}
        case True{}: {==}
    case True{} False{}:
      completed_masks(close, common, seen, Residual.append_cell(False{}, current), U32.sub(left, 1), residue)

def masks_exact(+rows: Nat, +modulus: U32, +remaining: Nat, +common: U32, +occupied: U32,
  +current: U32, +left: U32, +residue: U32, +bit: Bool) ->
  {Laws.packed_reading(Residual.step(Residual.Rules{rows, modulus}, remaining,
      Residual.Live{common, occupied, current, left, residue}, bit)) ==
    Laws.after_column(Nat.is_eq(Nat.mod(remaining, rows), 0n), common, occupied, Residual.append_cell(bit, current),
      Laws.budget_reading(Residual.step(Residual.Rules{rows, modulus}, remaining,
        Residual.Live{common, occupied, current, left, residue}, bit))) : Maybe<&2, Laws.PackedColumns>}:
  match bit:
    case False{}:
      zero_masks(U32.is_ne(current, 0), U32.is_zero(left), Nat.is_eq(Nat.mod(remaining, rows), 0n),
        common, occupied, current, left, residue)
    case True{}:
      completed_masks(Nat.is_eq(Nat.mod(remaining, rows), 0n), common, occupied,
        Residual.append_cell(True{}, current), left, Residual.one_residue(residue, modulus))

def Laws.codec_residual_step_columns_exact(rows, modulus, remaining, common, occupied, current, left, residue, bit):
  +after = Residual.step(Residual.Rules{rows, modulus}, remaining, Residual.Live{common, occupied, current, left, residue}, bit)
  +close = Nat.is_eq(Nat.mod(remaining, rows), 0n)
  +extended = Residual.append_cell(bit, current)
  +paid = Laws.pay(Laws.debit(U32.is_ne(current, 0), bit), U32.to_nat(left))
  +reading = Laws.budget_reading(after)
  Equal.trans(Maybe<&2, Laws.PackedColumns>, Laws.packed_reading(after),
    Laws.after_column(close, common, occupied, extended, reading), Laws.after_column(close, common, occupied, extended, paid),
    masks_exact(rows, modulus, remaining, common, occupied, current, left, residue, bit),
    Equal.cong(Maybe<&2, Nat>, Maybe<&2, Laws.PackedColumns>, balance => Laws.after_column(close, common, occupied, extended, balance),
      reading, paid, Laws.codec_residual_step_budget_exact(rows, modulus, remaining, common, occupied, current, left, residue, bit)))
