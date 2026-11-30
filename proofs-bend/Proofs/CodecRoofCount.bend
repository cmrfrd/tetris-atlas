import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./BoardCodec.bend as Board
import ./CodecBinomial.bend as BinomialProofs
import ./CodecBinomialLaws.bend as Binomial
import ./CodecPrefixCharge.bend as Prefix
import ./CodecRoofCountLaws.bend as Laws
import ./Height.bend as Height

def paired(+a: Nat, +b: Nat, +c: Nat, +d: Nat) ->
  {Nat.add(Nat.add(a, b), Nat.add(c, d)) == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}:
  +middle = Nat.add(b, Nat.add(c, d))
  +swap = Nat.add(c, Nat.add(b, d))
  Equal.trans(Nat, Nat.add(Nat.add(a, b), Nat.add(c, d)), Nat.add(a, middle),
    Nat.add(Nat.add(a, c), Nat.add(b, d)), A.add_assoc(a, b, Nat.add(c, d)),
    Equal.trans(Nat, Nat.add(a, middle), Nat.add(a, swap), Nat.add(Nat.add(a, c), Nat.add(b, d)),
      Equal.cong(Nat, Nat, inner => Nat.add(a, inner), middle, swap, A.add_swap(b, c, d)), Equal.sym(Nat, Nat.add(Nat.add(a, c), Nat.add(b, d)), Nat.add(a, swap), A.add_assoc(a, c, Nat.add(b, d)))))

def occupied_fits(+column: U32) -> {Nat.is_le(Cells.column_count(column), Game.height(column)) == True{} : Bool}:
  match column:
    case U32{+word}:
      A.le_right(Cells.column_count(column), Cells.column_height(column), Game.height(column),
        Equal.sym(Nat, Game.height(column), Cells.column_height(column), Height.exact(column)), Prefix.count_height_bound(32n, word))

def add_column(+column: U32, +stats: Catalog.BoardStats, +heights: Nat,
  prior: {Nat.add(Laws.cells(stats), Laws.holes(stats)) == heights : Nat}) ->
  {Nat.add(Laws.cells(Catalog.add_column(column, Cells.column_count(column), stats)),
    Laws.holes(Catalog.add_column(column, Cells.column_count(column), stats))) == Nat.add(Game.height(column), heights) : Nat}:
  match stats:
    case Catalog.Stats{common, occupied, +other_cells, +other_holes}:
      +cells = Cells.column_count(column)
      +height = Game.height(column)
      +holes = Nat.sub(height, cells)
      +together = Nat.add(cells, holes)
      +rest = Nat.add(other_cells, other_holes)
      Equal.trans(Nat, Nat.add(Nat.add(other_cells, cells), Nat.add(other_holes, holes)),
        Nat.add(rest, together), Nat.add(height, heights), paired(other_cells, cells, other_holes, holes),
        Equal.trans(Nat, Nat.add(rest, together), Nat.add(together, rest), Nat.add(height, heights), A.add_comm(rest, together),
          Equal.trans(Nat, Nat.add(together, rest), Nat.add(height, rest), Nat.add(height, heights),
            Equal.cong(Nat, Nat, n => Nat.add(n, rest), together, height, A.sub_partition(height, cells, occupied_fits(column))),
            Equal.cong(Nat, Nat, n => Nat.add(height, n), rest, heights, prior))))

def balance(+masks: +List<U32>) ->
  {Nat.add(Laws.cells(Catalog.measure(masks)), Laws.holes(Catalog.measure(masks))) == Laws.column_heights(masks) : Nat}:
  match masks:
    case Nil{}: {==}
    case Con{+column, +rest}:
      add_column(column, Catalog.measure(rest), Laws.column_heights(rest), balance(rest))

def Laws.codec_roof_catalog_holes_exact(masks):
  +cells = Laws.cells(Catalog.measure(masks))
  +holes = Laws.holes(Catalog.measure(masks))
  +height = Laws.column_heights(masks)
  +sum = Nat.add(cells, holes)
  Equal.trans(Nat, holes, Nat.sub(sum, cells), Nat.sub(height, cells),
    Equal.sym(Nat, Nat.sub(sum, cells), holes, Board.shifted_sub(cells, holes)),
    Equal.cong(Nat, Nat, n => Nat.sub(n, cells), sum, height, balance(masks)))

def sub_budget(+area: Nat, +removed: Nat, +cap: Nat) ->
  {Nat.is_le(Nat.sub(area, removed), cap) == Nat.is_le(area, Nat.add(removed, cap)) : Bool}:
  match area removed:
    case 0n removed:
      Equal.trans(Bool, Nat.is_le(0n, cap), True{}, Nat.is_le(0n, Nat.add(removed, cap)), A.zero_le(cap),
        Equal.sym(Bool, Nat.is_le(0n, Nat.add(removed, cap)), True{}, A.zero_le(Nat.add(removed, cap))))
    case 1n+a 0n: {==}
    case 1n+a 1n+r: sub_budget(a, r, cap)

def Laws.codec_roof_count_terminal_exact(area, occupied, cap, modulus):
  +left = Nat.is_le(Nat.sub(area, cap), occupied)
  +right = Nat.is_le(Nat.sub(area, occupied), cap)
  +a = Nat.is_le(area, Nat.add(cap, occupied))
  +b = Nat.is_le(area, Nat.add(occupied, cap))
  Equal.cong(Bool, Bool, fits => Bool.and(fits, Nat.is_eq(Nat.mod(occupied, modulus), 0n)), left, right,
    Equal.trans(Bool, left, a, right, sub_budget(area, cap, occupied),
      Equal.trans(Bool, a, b, right,
        Equal.cong(Nat, Bool, sum => Nat.is_le(area, sum), Nat.add(cap, occupied), Nat.add(occupied, cap), A.add_comm(cap, occupied)),
        Equal.sym(Bool, right, b, sub_budget(area, occupied, cap)))))

def min_self(+n: Nat) -> {Nat.min(n, n) == n : Nat}:
  match n:
    case 0n: {==}
    case 1n+k: Equal.cong(Nat, Nat, x => 1n+x, Nat.min(k, k), k, min_self(k))

def written(+free: Nat, terms: {Factors.write_terms(free, 0n, free, 0n, 1n, []) ==
  Binomial.weighted_fillings(Nat.min(free, Nat.sub(free, 0n)), 0n, free, 0n, 1n, 0n, []) : +List<Factors.Term>}) ->
  {Factors.write_terms(free, 0n, free, 0n, 1n, []) == Binomial.weighted_fillings(free, 0n, free, 0n, 1n, 0n, []) : +List<Factors.Term>}:
  +limit = Nat.min(free, Nat.sub(free, 0n))
  +simple = Equal.trans(Nat, limit, Nat.min(free, free), free,
    Equal.cong(Nat, Nat, n => Nat.min(free, n), Nat.sub(free, 0n), free, A.sub_zero(free)), min_self(free))
  Equal.trans(+List<Factors.Term>, Factors.write_terms(free, 0n, free, 0n, 1n, []),
    Binomial.weighted_fillings(limit, 0n, free, 0n, 1n, 0n, []), Binomial.weighted_fillings(free, 0n, free, 0n, 1n, 0n, []), terms,
    Equal.cong(Nat, +List<Factors.Term>, n => Binomial.weighted_fillings(n, 0n, free, 0n, 1n, 0n, []), limit, free, simple))

def Laws.codec_roof_count_row_factors_exact(width, fixed, free):
  Equal.cong(+List<Factors.Term>, +List<Count.Term>, terms => Count.row_terms(width, fixed, terms),
    Factors.write_terms(free, 0n, free, 0n, 1n, []),
    Binomial.weighted_fillings(free, 0n, free, 0n, 1n, 0n, []),
    written(free, Binomial.codec_factored_written_binomial_terms_exact(free, 0n, free, 0n, 1n, [])))

def less_neq(+cells: Nat, +width: Nat, fits: {Nat.is_le(cells, width) == True{} : Bool}) ->
  {Nat.is_lt(cells, width) == Bool.not(Nat.is_eq(cells, width)) : Bool}:
  match cells width:
    case 0n 0n: {==}
    case 0n 1n+k: {==}
    case 1n+k 0n: Empty.absurd({False{} == True{} : Bool}, A.false_true(fits))
    case 1n+a 1n+b: less_neq(a, b, fits)

def row_gate(+physical: Bool, +space: Bool) ->
  {Bool.and(physical, space) == Bool.and(space, Bool.or(physical, False{})) : Bool}:
  match physical space:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def Laws.codec_roof_count_row_gate_exact(width, fixed, free_filled, fits):
  +cells = Nat.add(fixed, free_filled)
  +nonempty = Nat.is_lt(0n, cells)
  +room = Bool.not(Nat.is_eq(cells, width))
  Equal.trans(Bool, Count.allowed(width, fixed, free_filled), Bool.and(nonempty, room),
    Free.allows_row(width, cells, True{}, False{}, True{}),
    Equal.cong(Bool, Bool, available => Bool.and(nonempty, available), Nat.is_lt(cells, width), room, less_neq(cells, width, fits)),
    row_gate(nonempty, room))
