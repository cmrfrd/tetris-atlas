import Base
import ../Tetris/Cells.bend as C
import ../Tetris/Game.bend as G
import ../Tetris/Placement.bend as P
import ./Arithmetic.bend as A
import ./SpriteRows.bend as SpriteRows

def bit_zero(+n: Nat, +row: Nat) -> {C.bit(n, Word.zero(n), row) == False{} : Bool}:
  match n row:
    case 0n _: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+r: bit_zero(p, r)

def cell_zero(+row: Nat) -> {C.cell(0, row) == False{} : Bool}:
  bit_zero(32n, row)

def zero_columns(+count: Nat) -> +List<U32>:
  match count:
    case 0n: []
    case 1n+p: Con{0, zero_columns(p)}

def row_bits_zero_columns(+count: Nat, +row: Nat) ->
  {C.row_bits(zero_columns(count), row) == C.bool_zeros(count) : +List<Bool>}:
  match count:
    case 0n: {==}
    case 1n+p:
      +head = cell_zero(row)
      +tail = row_bits_zero_columns(p, row)
      +head_exact = Equal.cong(Bool, +List<Bool>, value => Con{value, C.row_bits(zero_columns(p), row)},
        C.cell(0, row), False{}, head)
      +tail_exact = Equal.cong(+List<Bool>, +List<Bool>, rest => Con{False{}, rest},
        C.row_bits(zero_columns(p), row), C.bool_zeros(p), tail)
      Equal.trans(+List<Bool>, C.row_bits(zero_columns(1n+p), row),
        Con{False{}, C.row_bits(zero_columns(p), row)},
        C.bool_zeros(1n+p), head_exact, tail_exact)

def row_bits_append(+left: +List<U32>, +right: +List<U32>, +row: Nat) ->
  {C.row_bits(List.append(&2, U32, left, right), row) ==
   List.append(&2, Bool, C.row_bits(left, row), C.row_bits(right, row)) : +List<Bool>}:
  match left:
    case Nil{}: {==}
    case Con{head, tail}:
      Equal.cong(+List<Bool>, +List<Bool>, rest => Con{C.cell(head, row), rest},
        C.row_bits(List.append(&2, U32, tail, right), row),
        List.append(&2, Bool, C.row_bits(tail, row), C.row_bits(right, row)),
        row_bits_append(tail, right, row))

def row_bits_padded(+prefix: Nat, +middle: +List<U32>, +suffix: Nat, +row: Nat) ->
  {C.row_bits(List.append(&2, U32, zero_columns(prefix),
      List.append(&2, U32, middle, zero_columns(suffix))), row) ==
    C.row_zero_prefix(prefix, C.row_zero_suffix(suffix, C.row_bits(middle, row))) : +List<Bool>}:
  +middle_suffix = row_bits_append(middle, zero_columns(suffix), row)
  +all_parts = row_bits_append(zero_columns(prefix),
    List.append(&2, U32, middle, zero_columns(suffix)), row)
  +prefix_zero = row_bits_zero_columns(prefix, row)
  +suffix_zero = row_bits_zero_columns(suffix, row)
  +suffix_step = Equal.cong(+List<Bool>, +List<Bool>, bits =>
      List.append(&2, Bool, C.row_bits(middle, row), bits),
    C.row_bits(zero_columns(suffix), row), C.bool_zeros(suffix), suffix_zero)
  +prefix_step = Equal.cong(+List<Bool>, +List<Bool>, bits =>
      List.append(&2, Bool, bits, List.append(&2, Bool,
        C.row_bits(middle, row), C.bool_zeros(suffix))),
    C.row_bits(zero_columns(prefix), row), C.bool_zeros(prefix), prefix_zero)
  +suffix_mapped = Equal.trans(+List<Bool>,
    C.row_bits(List.append(&2, U32, middle, zero_columns(suffix)), row),
    List.append(&2, Bool, C.row_bits(middle, row), C.row_bits(zero_columns(suffix), row)),
    List.append(&2, Bool, C.row_bits(middle, row), C.bool_zeros(suffix)),
    middle_suffix, suffix_step)
  +mapped_middle = Equal.cong(+List<Bool>, +List<Bool>, bits =>
      List.append(&2, Bool, C.row_bits(zero_columns(prefix), row), bits),
    C.row_bits(List.append(&2, U32, middle, zero_columns(suffix)), row),
    List.append(&2, Bool, C.row_bits(middle, row), C.bool_zeros(suffix)),
    suffix_mapped)
  +mapped_prefix = Equal.trans(+List<Bool>,
    C.row_bits(List.append(&2, U32, zero_columns(prefix),
      List.append(&2, U32, middle, zero_columns(suffix))), row),
    List.append(&2, Bool, C.row_bits(zero_columns(prefix), row),
      C.row_bits(List.append(&2, U32, middle, zero_columns(suffix)), row)),
    List.append(&2, Bool, C.row_bits(zero_columns(prefix), row),
      List.append(&2, Bool, C.row_bits(middle, row), C.bool_zeros(suffix))),
    all_parts,
    mapped_middle)
  +mapped = Equal.trans(+List<Bool>,
    C.row_bits(List.append(&2, U32, zero_columns(prefix),
      List.append(&2, U32, middle, zero_columns(suffix))), row),
    List.append(&2, Bool, C.row_bits(zero_columns(prefix), row),
      List.append(&2, Bool, C.row_bits(middle, row), C.bool_zeros(suffix))),
    List.append(&2, Bool, C.bool_zeros(prefix),
      List.append(&2, Bool, C.row_bits(middle, row), C.bool_zeros(suffix))),
    mapped_prefix, prefix_step)
  Equal.trans(+List<Bool>,
    C.row_bits(List.append(&2, U32, zero_columns(prefix),
      List.append(&2, U32, middle, zero_columns(suffix))), row),
    List.append(&2, Bool, C.bool_zeros(prefix),
      List.append(&2, Bool, C.row_bits(middle, row), C.bool_zeros(suffix))),
    C.row_zero_prefix(prefix, C.row_zero_suffix(suffix, C.row_bits(middle, row))),
    mapped,
    {==})

def placed_row_padded(+column: Nat, +window: G.Window4, +prefix: Nat,
  +middle: +List<U32>, +suffix: Nat, +row: Nat,
  columns_exact: {C.columns(G.put_window(column, G.empty(), window)) ==
    List.append(&2, U32, zero_columns(prefix),
      List.append(&2, U32, middle, zero_columns(suffix))) : +List<U32>}) ->
  {C.row_observation(G.put_window(column, G.empty(), window), row) ==
    C.row_zero_prefix(prefix, C.row_zero_suffix(suffix, C.row_bits(middle, row))) : +List<Bool>}:
  +board_row = Equal.cong(+List<U32>, +List<Bool>, columns => C.row_bits(columns, row),
    C.columns(G.put_window(column, G.empty(), window)),
    List.append(&2, U32, zero_columns(prefix),
      List.append(&2, U32, middle, zero_columns(suffix))), columns_exact)
  Equal.trans(+List<Bool>, C.row_observation(G.put_window(column, G.empty(), window), row),
    C.row_bits(List.append(&2, U32, zero_columns(prefix),
      List.append(&2, U32, middle, zero_columns(suffix))), row),
    C.row_zero_prefix(prefix, C.row_zero_suffix(suffix, C.row_bits(middle, row))),
    board_row, row_bits_padded(prefix, middle, suffix, row))

def window_row_observation_form(+column: Nat, +window: G.Window4, +row: Nat) ->
  {C.row_observation(G.put_window(column, G.empty(), window), row) ==
    C.row_take(10n, C.row_zero_prefix(column,
      C.row_zero_suffix(6n, C.window_row_bits(window, row)))) : +List<Bool>}:
  match column window:
    case 0n G.Window4{a, b, c, d}:
      +padded = placed_row_padded(0n, G.Window4{a, b, c, d}, 0n,
        [a, b, c, d], 6n, row, {==})
      Equal.trans(+List<Bool>,
        C.row_observation(G.put_window(0n, G.empty(), G.Window4{a, b, c, d}), row),
        C.row_zero_prefix(0n, C.row_zero_suffix(6n,
          C.window_row_bits(G.Window4{a, b, c, d}, row))),
        C.row_take(10n, C.row_zero_prefix(0n, C.row_zero_suffix(6n,
          C.window_row_bits(G.Window4{a, b, c, d}, row)))), padded, {==})
    case 1n G.Window4{a, b, c, d}:
      +padded = placed_row_padded(1n, G.Window4{a, b, c, d}, 1n,
        [a, b, c, d], 5n, row, {==})
      Equal.trans(+List<Bool>,
        C.row_observation(G.put_window(1n, G.empty(), G.Window4{a, b, c, d}), row),
        C.row_zero_prefix(1n, C.row_zero_suffix(5n,
          C.window_row_bits(G.Window4{a, b, c, d}, row))),
        C.row_take(10n, C.row_zero_prefix(1n, C.row_zero_suffix(6n,
          C.window_row_bits(G.Window4{a, b, c, d}, row)))), padded, {==})
    case 2n G.Window4{a, b, c, d}:
      +padded = placed_row_padded(2n, G.Window4{a, b, c, d}, 2n,
        [a, b, c, d], 4n, row, {==})
      Equal.trans(+List<Bool>,
        C.row_observation(G.put_window(2n, G.empty(), G.Window4{a, b, c, d}), row),
        C.row_zero_prefix(2n, C.row_zero_suffix(4n,
          C.window_row_bits(G.Window4{a, b, c, d}, row))),
        C.row_take(10n, C.row_zero_prefix(2n, C.row_zero_suffix(6n,
          C.window_row_bits(G.Window4{a, b, c, d}, row)))), padded, {==})
    case 3n G.Window4{a, b, c, d}:
      +padded = placed_row_padded(3n, G.Window4{a, b, c, d}, 3n,
        [a, b, c, d], 3n, row, {==})
      Equal.trans(+List<Bool>,
        C.row_observation(G.put_window(3n, G.empty(), G.Window4{a, b, c, d}), row),
        C.row_zero_prefix(3n, C.row_zero_suffix(3n,
          C.window_row_bits(G.Window4{a, b, c, d}, row))),
        C.row_take(10n, C.row_zero_prefix(3n, C.row_zero_suffix(6n,
          C.window_row_bits(G.Window4{a, b, c, d}, row)))), padded, {==})
    case 4n G.Window4{a, b, c, d}:
      +padded = placed_row_padded(4n, G.Window4{a, b, c, d}, 4n,
        [a, b, c, d], 2n, row, {==})
      Equal.trans(+List<Bool>,
        C.row_observation(G.put_window(4n, G.empty(), G.Window4{a, b, c, d}), row),
        C.row_zero_prefix(4n, C.row_zero_suffix(2n,
          C.window_row_bits(G.Window4{a, b, c, d}, row))),
        C.row_take(10n, C.row_zero_prefix(4n, C.row_zero_suffix(6n,
          C.window_row_bits(G.Window4{a, b, c, d}, row)))), padded, {==})
    case 5n G.Window4{a, b, c, d}:
      +padded = placed_row_padded(5n, G.Window4{a, b, c, d}, 5n,
        [a, b, c, d], 1n, row, {==})
      Equal.trans(+List<Bool>,
        C.row_observation(G.put_window(5n, G.empty(), G.Window4{a, b, c, d}), row),
        C.row_zero_prefix(5n, C.row_zero_suffix(1n,
          C.window_row_bits(G.Window4{a, b, c, d}, row))),
        C.row_take(10n, C.row_zero_prefix(5n, C.row_zero_suffix(6n,
          C.window_row_bits(G.Window4{a, b, c, d}, row)))), padded, {==})
    case 6n G.Window4{a, b, c, d}:
      +padded = placed_row_padded(6n, G.Window4{a, b, c, d}, 6n,
        [a, b, c, d], 0n, row, {==})
      Equal.trans(+List<Bool>,
        C.row_observation(G.put_window(6n, G.empty(), G.Window4{a, b, c, d}), row),
        C.row_zero_prefix(6n, C.row_zero_suffix(0n,
          C.window_row_bits(G.Window4{a, b, c, d}, row))),
        C.row_take(10n, C.row_zero_prefix(6n, C.row_zero_suffix(6n,
          C.window_row_bits(G.Window4{a, b, c, d}, row)))), padded, {==})
    case 7n G.Window4{a, b, c, d}:
      +padded = placed_row_padded(7n, G.Window4{a, b, c, d}, 7n,
        [a, b, c], 0n, row, {==})
      Equal.trans(+List<Bool>,
        C.row_observation(G.put_window(7n, G.empty(), G.Window4{a, b, c, d}), row),
        C.row_zero_prefix(7n, C.row_zero_suffix(0n,
          C.row_bits([a, b, c], row))),
        C.row_take(10n, C.row_zero_prefix(7n, C.row_zero_suffix(6n,
          C.window_row_bits(G.Window4{a, b, c, d}, row)))), padded, {==})
    case 8n G.Window4{a, b, c, d}:
      +padded = placed_row_padded(8n, G.Window4{a, b, c, d}, 8n,
        [a, b], 0n, row, {==})
      Equal.trans(+List<Bool>,
        C.row_observation(G.put_window(8n, G.empty(), G.Window4{a, b, c, d}), row),
        C.row_zero_prefix(8n, C.row_zero_suffix(0n,
          C.row_bits([a, b], row))),
        C.row_take(10n, C.row_zero_prefix(8n, C.row_zero_suffix(6n,
          C.window_row_bits(G.Window4{a, b, c, d}, row)))), padded, {==})
    case 9n G.Window4{a, b, c, d}:
      +padded = placed_row_padded(9n, G.Window4{a, b, c, d}, 9n,
        [a], 0n, row, {==})
      Equal.trans(+List<Bool>,
        C.row_observation(G.put_window(9n, G.empty(), G.Window4{a, b, c, d}), row),
        C.row_zero_prefix(9n, C.row_zero_suffix(0n,
          C.row_bits([a], row))),
        C.row_take(10n, C.row_zero_prefix(9n, C.row_zero_suffix(6n,
          C.window_row_bits(G.Window4{a, b, c, d}, row)))), padded, {==})
    case 10n+p G.Window4{a, b, c, d}:
      +board_empty = Equal.cong(G.Board, +List<Bool>, board => C.row_observation(board, row),
        G.put_window(10n+p, G.empty(), G.Window4{a, b, c, d}), G.empty(), {==})
      +row_empty = row_bits_zero_columns(10n, row)
      Equal.trans(+List<Bool>,
        C.row_observation(G.put_window(10n+p, G.empty(), G.Window4{a, b, c, d}), row),
        C.row_observation(G.empty(), row), C.bool_zeros(10n),
        board_empty, row_empty)

def four_lanes(+a: Bool, +b: Bool, +c: Bool, +d: Bool) ->
  {C.row_at_most_one_run([a, b, c, d]) == C.contiguous_row4(a, b, c, d) : Bool}:
  match a b c d:
    case False{} False{} False{} False{}: {==}
    case False{} False{} False{} True{}: {==}
    case False{} False{} True{} False{}: {==}
    case False{} False{} True{} True{}: {==}
    case False{} True{} False{} False{}: {==}
    case False{} True{} False{} True{}: {==}
    case False{} True{} True{} False{}: {==}
    case False{} True{} True{} True{}: {==}
    case True{} False{} False{} False{}: {==}
    case True{} False{} False{} True{}: {==}
    case True{} False{} True{} False{}: {==}
    case True{} False{} True{} True{}: {==}
    case True{} True{} False{} False{}: {==}
    case True{} True{} False{} True{}: {==}
    case True{} True{} True{} False{}: {==}
    case True{} True{} True{} True{}: {==}

def sprite_row_bits_run(+window: G.Window4, +row: Nat,
  sprite_run: {C.sprite_row_run(window, row) == True{} : Bool}) ->
  {C.row_at_most_one_run(C.window_row_bits(window, row)) == True{} : Bool}:
  match window:
    case G.Window4{a, b, c, d}:
      +four = four_lanes(C.cell(a, row), C.cell(b, row), C.cell(c, row), C.cell(d, row))
      Equal.trans(Bool,
        C.row_at_most_one_run(C.window_row_bits(G.Window4{a, b, c, d}, row)),
        C.contiguous_row4(C.cell(a, row), C.cell(b, row), C.cell(c, row), C.cell(d, row)),
        True{}, four, sprite_run)

def all_false_append_false(+bits: +List<Bool>) ->
  {C.row_all_false(C.bool_append(bits, [False{}])) == C.row_all_false(bits) : Bool}:
  match bits:
    case Nil{}: {==}
    case Con{head, tail}:
      match head:
        case False{}: all_false_append_false(tail)
        case True{}: {==}

def run_suffix_append_false(+bits: +List<Bool>) ->
  {C.row_run_suffix(C.bool_append(bits, [False{}])) == C.row_run_suffix(bits) : Bool}:
  match bits:
    case Nil{}: {==}
    case Con{head, tail}:
      match head:
        case True{}: run_suffix_append_false(tail)
        case False{}: all_false_append_false(tail)

def one_run_append_false(+bits: +List<Bool>) ->
  {C.row_at_most_one_run(C.bool_append(bits, [False{}])) == C.row_at_most_one_run(bits) : Bool}:
  match bits:
    case Nil{}: {==}
    case Con{head, tail}:
      match head:
        case False{}: one_run_append_false(tail)
        case True{}: run_suffix_append_false(tail)

def bool_append_assoc(+left: +List<Bool>, +middle: +List<Bool>, +right: +List<Bool>) ->
  {C.bool_append(C.bool_append(left, middle), right) ==
   C.bool_append(left, C.bool_append(middle, right)) : +List<Bool>}:
  match left:
    case Nil{}: {==}
    case Con{head, tail}:
      Equal.cong(+List<Bool>, +List<Bool>, rest => Con{head, rest},
        C.bool_append(C.bool_append(tail, middle), right),
        C.bool_append(tail, C.bool_append(middle, right)),
        bool_append_assoc(tail, middle, right))

def bool_append_nil(+bits: +List<Bool>) -> {C.bool_append(bits, []) == bits : +List<Bool>}:
  match bits:
    case Nil{}: {==}
    case Con{head, tail}:
      Equal.cong(+List<Bool>, +List<Bool>, rest => Con{head, rest},
        C.bool_append(tail, []), tail, bool_append_nil(tail))

def false_cons_zeros(+count: Nat) ->
  {C.bool_append([False{}], C.bool_zeros(count)) == C.bool_zeros(1n+count) : +List<Bool>}:
  {==}

def one_run_zero_prefix(+bits: +List<Bool>, +count: Nat) ->
  {C.row_at_most_one_run(C.row_zero_prefix(count, bits)) == C.row_at_most_one_run(bits) : Bool}:
  match count:
    case 0n: {==}
    case 1n+p: one_run_zero_prefix(bits, p)

def all_false_zero_prefix_then_true(+count: Nat, +tail: +List<Bool>) ->
  {C.row_all_false(C.row_zero_prefix(count, Con{True{}, tail})) == False{} : Bool}:
  match count:
    case 0n: {==}
    case 1n+p: all_false_zero_prefix_then_true(p, tail)

def row_two_cell_gap_not_contiguous(+prefix: Nat, +gap: Nat, +tail: +List<Bool>) ->
  {C.row_at_most_one_run(C.row_zero_prefix(prefix,
    Con{True{}, C.row_zero_prefix(1n+gap, Con{True{}, tail})})) == False{} : Bool}:
  +core = all_false_zero_prefix_then_true(gap, tail)
  +margin = one_run_zero_prefix(
    Con{True{}, C.row_zero_prefix(1n+gap, Con{True{}, tail})}, prefix)
  Equal.trans(Bool,
    C.row_at_most_one_run(C.row_zero_prefix(prefix,
      Con{True{}, C.row_zero_prefix(1n+gap, Con{True{}, tail})})),
    C.row_at_most_one_run(
      Con{True{}, C.row_zero_prefix(1n+gap, Con{True{}, tail})}),
    False{}, margin, core)

def one_run_zero_suffix(+count: Nat, +bits: +List<Bool>) ->
  {C.row_at_most_one_run(C.row_zero_suffix(count, bits)) == C.row_at_most_one_run(bits) : Bool}:
  match count:
    case 0n:
      Equal.cong(+List<Bool>, Bool, row => C.row_at_most_one_run(row),
        C.bool_append(bits, []), bits, bool_append_nil(bits))
    case 1n+p:
      +assoc = bool_append_assoc(bits, [False{}], C.bool_zeros(p))
      +singleton = false_cons_zeros(p)
      +append_form = Equal.trans(+List<Bool>,
        C.bool_append(C.bool_append(bits, [False{}]), C.bool_zeros(p)),
        C.bool_append(bits, C.bool_append([False{}], C.bool_zeros(p))),
        C.row_zero_suffix(1n+p, bits),
        assoc,
        Equal.cong(+List<Bool>, +List<Bool>, suffix => C.bool_append(bits, suffix),
          C.bool_append([False{}], C.bool_zeros(p)), C.bool_zeros(1n+p), singleton))
      +append_run = Equal.cong(+List<Bool>, Bool, row => C.row_at_most_one_run(row),
        C.bool_append(C.bool_append(bits, [False{}]), C.bool_zeros(p)),
        C.row_zero_suffix(1n+p, bits), append_form)
      Equal.trans(Bool,
        C.row_at_most_one_run(C.row_zero_suffix(1n+p, bits)),
        C.row_at_most_one_run(C.bool_append(C.bool_append(bits, [False{}]), C.bool_zeros(p))),
        C.row_at_most_one_run(bits),
        Equal.sym(Bool,
          C.row_at_most_one_run(C.bool_append(C.bool_append(bits, [False{}]), C.bool_zeros(p))),
          C.row_at_most_one_run(C.row_zero_suffix(1n+p, bits)), append_run),
        Equal.trans(Bool,
          C.row_at_most_one_run(C.bool_append(C.bool_append(bits, [False{}]), C.bool_zeros(p))),
          C.row_at_most_one_run(C.bool_append(bits, [False{}])),
          C.row_at_most_one_run(bits),
          one_run_zero_suffix(p, C.bool_append(bits, [False{}])),
          one_run_append_false(bits)))

def all_false_take(+count: Nat, +bits: +List<Bool>,
  no_true: {C.row_all_false(bits) == True{} : Bool}) ->
  {C.row_all_false(C.row_take(count, bits)) == True{} : Bool}:
  match count bits:
    case 0n _: {==}
    case 1n+p Nil{}: {==}
    case 1n+p Con{False{}, tail}: all_false_take(p, tail, no_true)
    case 1n+p Con{True{}, tail}:
      Empty.absurd({C.row_all_false(C.row_take(1n+p, Con{True{}, tail})) == True{} : Bool},
        A.false_true(no_true))

def run_suffix_take(+count: Nat, +bits: +List<Bool>,
  run: {C.row_run_suffix(bits) == True{} : Bool}) ->
  {C.row_run_suffix(C.row_take(count, bits)) == True{} : Bool}:
  match count bits:
    case 0n _: {==}
    case 1n+p Nil{}: {==}
    case 1n+p Con{True{}, tail}: run_suffix_take(p, tail, run)
    case 1n+p Con{False{}, tail}: all_false_take(p, tail, run)

def one_run_take(+count: Nat, +bits: +List<Bool>,
  run: {C.row_at_most_one_run(bits) == True{} : Bool}) ->
  {C.row_at_most_one_run(C.row_take(count, bits)) == True{} : Bool}:
  match count bits:
    case 0n _: {==}
    case 1n+p Nil{}: {==}
    case 1n+p Con{False{}, tail}: one_run_take(p, tail, run)
    case 1n+p Con{True{}, tail}: run_suffix_take(p, tail, run)

def window_row_embeds_one_run(+column: Nat, +window: G.Window4, +row: Nat,
  sprite_run: {C.sprite_row_run(window, row) == True{} : Bool}) ->
  {C.row_at_most_one_run(C.row_observation(G.put_window(column, G.empty(), window), row)) == True{} : Bool}:
  +lanes = C.window_row_bits(window, row)
  +lanes_run = sprite_row_bits_run(window, row, sprite_run)
  +suffix = one_run_zero_suffix(6n, lanes)
  +suffix_run = Equal.trans(Bool,
    C.row_at_most_one_run(C.row_zero_suffix(6n, lanes)),
    C.row_at_most_one_run(lanes), True{}, suffix, lanes_run)
  +prefix = one_run_zero_prefix(C.row_zero_suffix(6n, lanes), column)
  +prefix_run = Equal.trans(Bool,
    C.row_at_most_one_run(C.row_zero_prefix(column, C.row_zero_suffix(6n, lanes))),
    C.row_at_most_one_run(C.row_zero_suffix(6n, lanes)), True{}, prefix, suffix_run)
  +take = one_run_take(10n,
    C.row_zero_prefix(column, C.row_zero_suffix(6n, lanes)), prefix_run)
  +row_form = window_row_observation_form(column, window, row)
  +row_run_form = Equal.cong(+List<Bool>, Bool, bits => C.row_at_most_one_run(bits),
    C.row_observation(G.put_window(column, G.empty(), window), row),
    C.row_take(10n, C.row_zero_prefix(column, C.row_zero_suffix(6n, lanes))), row_form)
  Equal.trans(Bool,
    C.row_at_most_one_run(C.row_observation(G.put_window(column, G.empty(), window), row)),
    C.row_at_most_one_run(C.row_take(10n,
      C.row_zero_prefix(column, C.row_zero_suffix(6n, lanes)))), True{}, row_run_form, take)

def canonical_sprite_board_row(+piece: G.Piece, +rotation: G.Rotation,
  +column: Nat, +shift: Nat, +row: Nat) ->
  {C.row_at_most_one_run(C.row_observation(
    P.sprite_board(G.shape(piece, rotation), column, shift), row)) == True{} : Bool}:
  window_row_embeds_one_run(column,
    P.sprite_window(G.shape(piece, rotation), shift), row,
    SpriteRows.exact_shifted(piece, rotation, shift, row))
