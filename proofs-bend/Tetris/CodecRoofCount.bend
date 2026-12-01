# Exact row coefficients for a fixed column profile word and any fixed cells.
# Once every column height is fixed, holes = sum of heights - occupied cells.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecFactors.bend as Factors
import ./CodecPacked.bend as Packed
import ./CodecRoofProfile.bend as Profiles
import ./CodecRowSweep.bend as Sweep

type Lane is Data:
  Lane{profile: Profiles.Profile, ones: U32, zeros: U32}

type Fixed is Data:
  Fixed{ones: U32, zeros: U32}

type Plan is Data:
  Plan{height: Nat, total: Nat, columns: +List<Fixed>}

def include_lane(fits: Bool, +height: Nat, +ones: U32, +zeros: U32, tail: Maybe<&2, Plan>) -> Maybe<&2, Plan>:
  match fits tail:
    case True{} Some{Plan{highest, total, columns}}:
      Some{Plan{Nat.max(height, highest), Nat.add(height, total), Con{Fixed{ones, zeros}, columns}}}
    case _ _: None{}

def prepare(lanes: +List<Lane>, +rows: Nat) -> Maybe<&2, Plan>:
  match lanes:
    case Nil{}: Some{Plan{0n, 0n, []}}
    case Con{Lane{+profile, must_fill, must_empty}, tail}:
      Profiles.Profile{height, run} = profile
      +ones = U32.or(must_fill, Profiles.filled(profile))
      +zeros = U32.or(must_empty, Profiles.empty(profile))
      include_lane(Bool.and(Profiles.valid(rows, profile), U32.is_zero(U32.and(ones, zeros))),
        height, ones, zeros, prepare(tail, rows))

type Row is Data:
  Row{filled: Nat, free: Nat}

def append_row(filled: Bool, empty: Bool, row: Row) -> Row:
  match filled empty row:
    case True{} _ Row{ones, free}: Row{1n+ones, free}
    case False{} True{} Row{ones, free}: Row{ones, free}
    case False{} False{} Row{ones, free}: Row{ones, 1n+free}

def row_at(columns: +List<Fixed>, +row: Nat) -> Row:
  match columns:
    case Nil{}: Row{0n, 0n}
    case Con{Fixed{ones, zeros}, tail}:
      +bit = U32.shln(1, row)
      append_row(U32.is_ne(U32.and(ones, bit), 0), U32.is_ne(U32.and(zeros, bit), 0), row_at(tail, row))

def allowed(+width: Nat, +filled: Nat, +free_cells: Nat) -> Bool:
  +cells = Nat.add(filled, free_cells)
  Bool.and(Nat.is_lt(0n, cells), Nat.is_lt(cells, width))

type Term is Data:
  Term{cells: Nat, weight: Nat}

def keep_weight(legal: Bool, weight: Nat) -> Nat:
  match legal:
    case False{}: 0n
    case True{}: weight

def row_terms(+width: Nat, +filled: Nat, terms: +List<Factors.Term>) -> +List<Term>:
  match terms:
    case Nil{}: []
    case Con{Factors.Monomial{+chosen, _, weight}, rest}:
      Con{Term{Nat.add(filled, chosen), keep_weight(allowed(width, filled, chosen), weight)}, row_terms(width, filled, rest)}

def factor(width: Nat, row: Row) -> +List<Term>:
  Row{fixed, +free} = row
  row_terms(width, fixed, Factors.write_terms(free, 0n, free, 0n, 1n, []))

def scatter_with(~add: Digits.Number -> Digits.Number -> Digits.Number, ~scale: Nat -> Digits.Number -> Digits.Number,
  terms: +List<Term>, +index: Nat, +amount: Digits.Number, target: Array<Digits.Number>) -> Array<Digits.Number>:
  match terms:
    case Nil{}: target
    case Con{Term{_, 0n}, rest}: scatter_with(~add, ~scale, rest, index, amount, target)
    case Con{Term{cells, 1n+w}, rest}:
      next = Sweep.add_mass(~Digits.Number, ~add, U32.from_nat(Nat.add(index, cells)), scale(1n+w, amount), target)
      scatter_with(~add, ~scale, rest, index, amount, next)

def scatter(terms: +List<Term>, +index: Nat, +amount: Digits.Number, target: Array<Digits.Number>) -> Array<Digits.Number>:
  scatter_with(~Digits.add, ~Digits.scale_weight, terms, index, amount, target)

def scatter_live(zero: Bool, terms: +List<Term>, index: Nat, amount: Digits.Number, target: Array<Digits.Number>) -> Array<Digits.Number>:
  match zero:
    case True{}: target
    case False{}: scatter(terms, index, amount, target)

def transfer(+terms: +List<Term>, +index: Nat, entry: Array<Digits.Number> & Digits.Number, target: Array<Digits.Number>) ->
  Array<Digits.Number> & Array<Digits.Number>:
  (source, +amount) = entry
  (source, scatter_live(Digits.is_zero(amount), terms, index, amount, target))

def layer(left: Nat, +index: Nat, +terms: +List<Term>, layers: Array<Digits.Number> & Array<Digits.Number>) ->
  Array<Digits.Number>:
  match left:
    case 0n:
      (source, target) = layers
      target
    case 1n+k:
      (source, target) = layers
      layer(k, 1n+index, terms, transfer(terms, index, Array.get(Digits.Number, source, U32.from_nat(index)), target))

def sweep(rows: Nat, +width: Nat, +slots: Nat, +columns: +List<Fixed>, source: Array<Digits.Number>) -> Array<Digits.Number>:
  match rows:
    case 0n: source
    case 1n++k:
      next = layer(slots, 0n, factor(width, row_at(columns, k)),
        (source, Array.new(Digits.Number, Packed.slot_depth(slots), Digits.NumberZero{})))
      sweep(k, width, slots, columns, next)

def finish_one_at(valid: Bool, lower: Nat, upper: Nat, amount: Digits.Number, total: Digits.Number) -> Digits.Number:
  match valid:
    case False{}: total
    case True{}: Digits.add_at(Digits.radix_at(upper, lower), total, amount)

def accept_segment(+index: Nat, min_cells: Nat, upper_cells: Nat, modulus: Nat) -> Bool:
  Bool.and(Nat.is_le(min_cells, index), Nat.is_eq(Nat.mod(Nat.add(upper_cells, index), modulus), 0n))

def accept_total(index: Nat, min_cells: Nat, modulus: Nat) -> Bool:
  accept_segment(index, min_cells, 0n, modulus)

def total(left: Nat, +index: Nat, +min_cells: Nat, +upper_cells: Nat, +modulus: Nat,
  entry: Array<Digits.Number> & Digits.Number, prior: Digits.Number) -> Array<Digits.Number> & Digits.Number:
  match left:
    case 0n:
      (source, amount) = entry
      (source, finish_one_at(accept_segment(index, min_cells, upper_cells, modulus), Digits.lower_quota(), Digits.upper_quota(), amount, prior))
    case 1n+k:
      (source, amount) = entry
      +next : Nat = 1n+index
      total(k, next, min_cells, upper_cells, modulus, Array.get(Digits.Number, source, U32.from_nat(next)), finish_one_at(accept_segment(index, min_cells, upper_cells, modulus), Digits.lower_quota(), Digits.upper_quota(), amount, prior))

def mass(counted: Array<Digits.Number> & Digits.Number) -> Digits.Number:
  (_, value) = counted
  value

def coefficients(rows: Nat, width: Nat, +area: Nat, columns: +List<Fixed>) -> Array<Digits.Number>:
  +slots : Nat = 1n+area
  initial = Array.set(Digits.Number, Array.new(Digits.Number, Packed.slot_depth(slots), Digits.NumberZero{}), 0, Digits.single(1n))
  sweep(rows, width, slots, columns, initial)

def measure(+width: Nat, +hole_cap: Nat, plan: Maybe<&2, Plan>) -> Digits.Number:
  match plan:
    case Some{Plan{height, +area, columns}}:
      counted = coefficients(height, width, area, columns)
      +need = Nat.sub(area, hole_cap)
      +modulus = Catalog.cell_modulus(Nat.mod(width, 4n))
      mass(total(area, 0n, need, 0n, modulus,
        Array.get(Digits.Number, counted, 0), Digits.NumberZero{}))
    case None{}: Digits.NumberZero{}

def count_if(key: Catalog.Key, lanes: +List<Lane>, valid: Bool) -> Digits.Number:
  match key valid:
    case _ False{}: Digits.NumberZero{}
    case Catalog.CodecKey{Catalog.Dimensions{width, playable}, rows, holes} True{}:
      measure(width, holes, prepare(lanes, rows))

def count(+key: Catalog.Key, +lanes: +List<Lane>) -> Digits.Number:
  Catalog.CodecKey{Catalog.Dimensions{+width, playable}, rows, holes} = key
  count_if(key, lanes, Bool.and(Catalog.valid(key), Nat.is_eq(List.length(&2, Lane, lanes), width)))
