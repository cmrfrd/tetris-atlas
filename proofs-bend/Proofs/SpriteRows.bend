import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Placement.bend as P
import ./Arithmetic.bend as A
import ./FilterIndex.bend as FilterIndex
import ./Rows.bend as Rows
import ./Scan.bend as Scan

# Finite catalog check at zero shift. Rows 28..31 are kept as four named
# fields in C.SpriteRowRuns so empty rows are checked along with occupied ones.
def exact(+piece: G.Piece, +rotation: G.Rotation) ->
  {C.sprite_row_runs(P.sprite_window(G.shape(piece, rotation), 0n))
    == C.SpriteRowRuns{True{}, True{}, True{}, True{}} : C.SpriteRowRuns}:
  match piece rotation:
    case G.O{} _: {==}
    case G.I{} G.R0{}: {==}
    case G.I{} G.R90{}: {==}
    case G.I{} G.R180{}: {==}
    case G.I{} G.R270{}: {==}
    case G.S{} G.R0{}: {==}
    case G.S{} G.R90{}: {==}
    case G.S{} G.R180{}: {==}
    case G.S{} G.R270{}: {==}
    case G.Z{} G.R0{}: {==}
    case G.Z{} G.R90{}: {==}
    case G.Z{} G.R180{}: {==}
    case G.Z{} G.R270{}: {==}
    case G.T{} G.R0{}: {==}
    case G.T{} G.R90{}: {==}
    case G.T{} G.R180{}: {==}
    case G.T{} G.R270{}: {==}
    case G.L{} G.R0{}: {==}
    case G.L{} G.R90{}: {==}
    case G.L{} G.R180{}: {==}
    case G.L{} G.R270{}: {==}
    case G.J{} G.R0{}: {==}
    case G.J{} G.R90{}: {==}
    case G.J{} G.R180{}: {==}
    case G.J{} G.R270{}: {==}

# A row index at or above a word's width observes false.
def bit_above_width(+n: Nat, +word: Word(n), +row: Nat,
  above: {Nat.is_le(n, row) == True{} : Bool}) ->
  {C.bit(n, word, row) == False{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word row:
        case WCon{head, tail} 0n:
          Empty.absurd({C.bit(1n+p, WCon{head, tail}, 0n) == False{} : Bool},
            A.false_true(above))
        case WCon{head, tail} 1n+r:
          bit_above_width(p, tail, r, above)

def cell_above_width(+column: U32, +row: Nat,
  above: {Nat.is_le(32n, row) == True{} : Bool}) ->
  {C.cell(column, row) == False{} : Bool}:
  match column:
    case U32{+word}: bit_above_width(32n, word, row, above)

def and_false(+left: Bool) -> {Bool.and(left, False{}) == False{} : Bool}:
  match left:
    case False{}: {==}
    case True{}: {==}

# The shared packed-cell mask removes all low rows before the sprite shift.
def packed_low_zero(+column: U32, +row: Nat,
  below: {Nat.is_lt(row, 28n) == True{} : Bool}) ->
  {C.cell(G.packed_cells(column), row) == False{} : Bool}:
  Equal.trans(Bool,
    C.cell(G.packed_cells(column), row),
    Bool.and(C.cell(column, row), C.cell(4026531840, row)),
    False{},
    Rows.cell_and(column, 4026531840, row),
    Equal.trans(Bool,
      Bool.and(C.cell(column, row), C.cell(4026531840, row)),
      Bool.and(C.cell(column, row), False{}), False{},
      Equal.cong(Bool, Bool, bit => Bool.and(C.cell(column, row), bit),
        C.cell(4026531840, row), False{}, Scan.below(4026531840, row, below)),
      and_false(C.cell(column, row))))

# A fixed-width bit observation above row 31 is false, including for large Nats.
def packed_high_zero(+column: U32, +row: Nat,
  above: {Nat.is_le(32n, row) == True{} : Bool}) ->
  {C.cell(G.packed_cells(column), row) == False{} : Bool}:
  cell_above_width(G.packed_cells(column), row, above)

def empty_prefix_row_run(+a: U32, +b: U32, +c: U32, +d: U32, +row: Nat,
  za: {C.cell(a, row) == False{} : Bool},
  zb: {C.cell(b, row) == False{} : Bool}) ->
  {C.contiguous_row4(C.cell(a, row), C.cell(b, row), C.cell(c, row), C.cell(d, row)) == True{} : Bool}:
  +a_step = Equal.cong(Bool, Bool,
    bit => C.contiguous_row4(bit, C.cell(b, row), C.cell(c, row), C.cell(d, row)),
    C.cell(a, row), False{}, za)
  +b_step = Equal.cong(Bool, Bool,
    bit => C.contiguous_row4(False{}, bit, C.cell(c, row), C.cell(d, row)),
    C.cell(b, row), False{}, zb)
  Equal.trans(Bool,
    C.contiguous_row4(C.cell(a, row), C.cell(b, row), C.cell(c, row), C.cell(d, row)),
    C.contiguous_row4(False{}, False{}, C.cell(c, row), C.cell(d, row)), True{},
    Equal.trans(Bool,
      C.contiguous_row4(C.cell(a, row), C.cell(b, row), C.cell(c, row), C.cell(d, row)),
      C.contiguous_row4(False{}, C.cell(b, row), C.cell(c, row), C.cell(d, row)),
      C.contiguous_row4(False{}, False{}, C.cell(c, row), C.cell(d, row)),
      a_step, b_step),
    {==})

def packed_empty_low(+a: U32, +b: U32, +c: U32, +d: U32, +row: Nat,
  +below: {Nat.is_lt(row, 28n) == True{} : Bool}) ->
  {C.contiguous_row4(C.cell(G.packed_cells(a), row), C.cell(G.packed_cells(b), row),
    C.cell(G.packed_cells(c), row), C.cell(G.packed_cells(d), row)) == True{} : Bool}:
  empty_prefix_row_run(G.packed_cells(a), G.packed_cells(b), G.packed_cells(c), G.packed_cells(d), row,
    packed_low_zero(a, row, below), packed_low_zero(b, row, below))

def packed_empty_high(+a: U32, +b: U32, +c: U32, +d: U32, +row: Nat,
  +above: {Nat.is_le(32n, row) == True{} : Bool}) ->
  {C.contiguous_row4(C.cell(G.packed_cells(a), row), C.cell(G.packed_cells(b), row),
    C.cell(G.packed_cells(c), row), C.cell(G.packed_cells(d), row)) == True{} : Bool}:
  empty_prefix_row_run(G.packed_cells(a), G.packed_cells(b), G.packed_cells(c), G.packed_cells(d), row,
    packed_high_zero(a, row, above), packed_high_zero(b, row, above))

def row28_result(runs: C.SpriteRowRuns) -> Bool:
  C.SpriteRowRuns{row28, row29, row30, row31} = runs
  row28

def row29_result(runs: C.SpriteRowRuns) -> Bool:
  C.SpriteRowRuns{row28, row29, row30, row31} = runs
  row29

def row30_result(runs: C.SpriteRowRuns) -> Bool:
  C.SpriteRowRuns{row28, row29, row30, row31} = runs
  row30

def row31_result(runs: C.SpriteRowRuns) -> Bool:
  C.SpriteRowRuns{row28, row29, row30, row31} = runs
  row31

def exact_row28(+piece: G.Piece, +rotation: G.Rotation) ->
  {C.sprite_row_run(P.sprite_window(G.shape(piece, rotation), 0n), 28n) == True{} : Bool}:
  Equal.cong(C.SpriteRowRuns, Bool, row28_result,
    C.sprite_row_runs(P.sprite_window(G.shape(piece, rotation), 0n)),
    C.SpriteRowRuns{True{}, True{}, True{}, True{}}, exact(piece, rotation))

def exact_row29(+piece: G.Piece, +rotation: G.Rotation) ->
  {C.sprite_row_run(P.sprite_window(G.shape(piece, rotation), 0n), 29n) == True{} : Bool}:
  Equal.cong(C.SpriteRowRuns, Bool, row29_result,
    C.sprite_row_runs(P.sprite_window(G.shape(piece, rotation), 0n)),
    C.SpriteRowRuns{True{}, True{}, True{}, True{}}, exact(piece, rotation))

def exact_row30(+piece: G.Piece, +rotation: G.Rotation) ->
  {C.sprite_row_run(P.sprite_window(G.shape(piece, rotation), 0n), 30n) == True{} : Bool}:
  Equal.cong(C.SpriteRowRuns, Bool, row30_result,
    C.sprite_row_runs(P.sprite_window(G.shape(piece, rotation), 0n)),
    C.SpriteRowRuns{True{}, True{}, True{}, True{}}, exact(piece, rotation))

def exact_row31(+piece: G.Piece, +rotation: G.Rotation) ->
  {C.sprite_row_run(P.sprite_window(G.shape(piece, rotation), 0n), 31n) == True{} : Bool}:
  Equal.cong(C.SpriteRowRuns, Bool, row31_result,
    C.sprite_row_runs(P.sprite_window(G.shape(piece, rotation), 0n)),
    C.SpriteRowRuns{True{}, True{}, True{}, True{}}, exact(piece, rotation))

def low_source_row(+shape: G.Shape, +row: Nat,
  +below: {Nat.is_lt(row, 28n) == True{} : Bool}) ->
  {C.sprite_row_run(P.sprite_window(shape, 0n), row) == True{} : Bool}:
  match shape:
    case G.Shape{+a, +b, +c, +d, width}:
      packed_empty_low(a, b, c, d, row, below)

def high_source_row(+shape: G.Shape, +row: Nat,
  +above: {Nat.is_le(32n, row) == True{} : Bool}) ->
  {C.sprite_row_run(P.sprite_window(shape, 0n), row) == True{} : Bool}:
  match shape:
    case G.Shape{+a, +b, +c, +d, width}:
      packed_empty_high(a, b, c, d, row, above)

def source_row_run(+piece: G.Piece, +rotation: G.Rotation, +row: Nat) ->
  {C.sprite_row_run(P.sprite_window(G.shape(piece, rotation), 0n), row) == True{} : Bool}:
  match row:
    case 0n: low_source_row(G.shape(piece, rotation), 0n, {==})
    case 1n: low_source_row(G.shape(piece, rotation), 1n, {==})
    case 2n: low_source_row(G.shape(piece, rotation), 2n, {==})
    case 3n: low_source_row(G.shape(piece, rotation), 3n, {==})
    case 4n: low_source_row(G.shape(piece, rotation), 4n, {==})
    case 5n: low_source_row(G.shape(piece, rotation), 5n, {==})
    case 6n: low_source_row(G.shape(piece, rotation), 6n, {==})
    case 7n: low_source_row(G.shape(piece, rotation), 7n, {==})
    case 8n: low_source_row(G.shape(piece, rotation), 8n, {==})
    case 9n: low_source_row(G.shape(piece, rotation), 9n, {==})
    case 10n: low_source_row(G.shape(piece, rotation), 10n, {==})
    case 11n: low_source_row(G.shape(piece, rotation), 11n, {==})
    case 12n: low_source_row(G.shape(piece, rotation), 12n, {==})
    case 13n: low_source_row(G.shape(piece, rotation), 13n, {==})
    case 14n: low_source_row(G.shape(piece, rotation), 14n, {==})
    case 15n: low_source_row(G.shape(piece, rotation), 15n, {==})
    case 16n: low_source_row(G.shape(piece, rotation), 16n, {==})
    case 17n: low_source_row(G.shape(piece, rotation), 17n, {==})
    case 18n: low_source_row(G.shape(piece, rotation), 18n, {==})
    case 19n: low_source_row(G.shape(piece, rotation), 19n, {==})
    case 20n: low_source_row(G.shape(piece, rotation), 20n, {==})
    case 21n: low_source_row(G.shape(piece, rotation), 21n, {==})
    case 22n: low_source_row(G.shape(piece, rotation), 22n, {==})
    case 23n: low_source_row(G.shape(piece, rotation), 23n, {==})
    case 24n: low_source_row(G.shape(piece, rotation), 24n, {==})
    case 25n: low_source_row(G.shape(piece, rotation), 25n, {==})
    case 26n: low_source_row(G.shape(piece, rotation), 26n, {==})
    case 27n: low_source_row(G.shape(piece, rotation), 27n, {==})
    case 28n: exact_row28(piece, rotation)
    case 29n: exact_row29(piece, rotation)
    case 30n: exact_row30(piece, rotation)
    case 31n: exact_row31(piece, rotation)
    case 32n+p: high_source_row(G.shape(piece, rotation), 32n+p, A.zero_le(p))

def shift_run(+a: U32, +b: U32, +c: U32, +d: U32,
  +shift: Nat, +row: Nat,
  source: {C.contiguous_row4(C.cell(a, Nat.add(row, shift)),
    C.cell(b, Nat.add(row, shift)), C.cell(c, Nat.add(row, shift)),
    C.cell(d, Nat.add(row, shift))) == True{} : Bool}) ->
  {C.contiguous_row4(C.cell(U32.shrn(a, shift), row),
    C.cell(U32.shrn(b, shift), row), C.cell(U32.shrn(c, shift), row),
    C.cell(U32.shrn(d, shift), row)) == True{} : Bool}:
  +a_cell = FilterIndex.shrn_cell_index(a, shift, row)
  +b_cell = FilterIndex.shrn_cell_index(b, shift, row)
  +c_cell = FilterIndex.shrn_cell_index(c, shift, row)
  +d_cell = FilterIndex.shrn_cell_index(d, shift, row)
  +a_step = Equal.cong(Bool, Bool,
    bit => C.contiguous_row4(bit, C.cell(U32.shrn(b, shift), row),
      C.cell(U32.shrn(c, shift), row), C.cell(U32.shrn(d, shift), row)),
    C.cell(U32.shrn(a, shift), row), C.cell(a, Nat.add(row, shift)), a_cell)
  +b_step = Equal.cong(Bool, Bool,
    bit => C.contiguous_row4(C.cell(a, Nat.add(row, shift)), bit,
      C.cell(U32.shrn(c, shift), row), C.cell(U32.shrn(d, shift), row)),
    C.cell(U32.shrn(b, shift), row), C.cell(b, Nat.add(row, shift)), b_cell)
  +c_step = Equal.cong(Bool, Bool,
    bit => C.contiguous_row4(C.cell(a, Nat.add(row, shift)),
      C.cell(b, Nat.add(row, shift)), bit, C.cell(U32.shrn(d, shift), row)),
    C.cell(U32.shrn(c, shift), row), C.cell(c, Nat.add(row, shift)), c_cell)
  +d_step = Equal.cong(Bool, Bool,
    bit => C.contiguous_row4(C.cell(a, Nat.add(row, shift)),
      C.cell(b, Nat.add(row, shift)), C.cell(c, Nat.add(row, shift)), bit),
    C.cell(U32.shrn(d, shift), row), C.cell(d, Nat.add(row, shift)), d_cell)
  Equal.trans(Bool,
    C.contiguous_row4(C.cell(U32.shrn(a, shift), row),
      C.cell(U32.shrn(b, shift), row), C.cell(U32.shrn(c, shift), row),
      C.cell(U32.shrn(d, shift), row)),
    C.contiguous_row4(C.cell(a, Nat.add(row, shift)),
      C.cell(U32.shrn(b, shift), row), C.cell(U32.shrn(c, shift), row),
      C.cell(U32.shrn(d, shift), row)), True{},
    a_step, Equal.trans(Bool,
      C.contiguous_row4(C.cell(a, Nat.add(row, shift)),
        C.cell(U32.shrn(b, shift), row), C.cell(U32.shrn(c, shift), row),
        C.cell(U32.shrn(d, shift), row)),
      C.contiguous_row4(C.cell(a, Nat.add(row, shift)),
        C.cell(b, Nat.add(row, shift)), C.cell(U32.shrn(c, shift), row),
        C.cell(U32.shrn(d, shift), row)), True{},
      b_step, Equal.trans(Bool,
        C.contiguous_row4(C.cell(a, Nat.add(row, shift)),
          C.cell(b, Nat.add(row, shift)), C.cell(U32.shrn(c, shift), row),
          C.cell(U32.shrn(d, shift), row)),
        C.contiguous_row4(C.cell(a, Nat.add(row, shift)),
          C.cell(b, Nat.add(row, shift)), C.cell(c, Nat.add(row, shift)),
          C.cell(U32.shrn(d, shift), row)), True{},
        c_step, Equal.trans(Bool,
          C.contiguous_row4(C.cell(a, Nat.add(row, shift)),
            C.cell(b, Nat.add(row, shift)), C.cell(c, Nat.add(row, shift)),
            C.cell(U32.shrn(d, shift), row)),
          C.contiguous_row4(C.cell(a, Nat.add(row, shift)),
            C.cell(b, Nat.add(row, shift)), C.cell(c, Nat.add(row, shift)),
            C.cell(d, Nat.add(row, shift))), True{}, d_step, source))))

def lift_shape_shift(+shape: G.Shape, +shift: Nat, +row: Nat,
  source: {C.sprite_row_run(P.sprite_window(shape, 0n), Nat.add(row, shift)) == True{} : Bool}) ->
  {C.sprite_row_run(P.sprite_window(shape, shift), row) == True{} : Bool}:
  match shape:
    case G.Shape{+a, +b, +c, +d, width}:
      shift_run(G.packed_cells(a), G.packed_cells(b), G.packed_cells(c),
        G.packed_cells(d), shift, row, source)

def exact_shifted(+piece: G.Piece, +rotation: G.Rotation,
  +shift: Nat, +row: Nat) ->
  {C.sprite_row_run(P.sprite_window(G.shape(piece, rotation), shift), row) == True{} : Bool}:
  lift_shape_shift(G.shape(piece, rotation), shift, row,
    source_row_run(piece, rotation, Nat.add(row, shift)))
