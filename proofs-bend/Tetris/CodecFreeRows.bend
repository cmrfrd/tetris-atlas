# When holes are unrestricted, each row can be counted independently.
# Leading empty rows have one history. After that, count nonempty rows.
import Base
import ./CodecFactors.bend as Factors

type Row is Data:
  Row{
    allow_zero: Bool, allow_one: Bool,
    completed_full: Bool, completed_occupied: Bool, completed_above: Bool
  }

def allows_row(+width: Nat, +occupied: Nat, full: Bool, seen_here: Bool, seen_above: Bool) -> Bool:
  Bool.and(Bool.not(Bool.and(full, Nat.is_eq(occupied, width))),
    Bool.or(Bool.or(seen_here, Nat.is_lt(0n, occupied)), Bool.not(seen_above)))

def row_masks(+row: Nat, ones: U32, zeros: U32, common: U32, +occupied: U32) -> Row:
  +bit = U32.shln(1, row)
  Row{U32.is_zero(U32.and(ones, bit)), U32.is_zero(U32.and(zeros, bit)),
    U32.is_ne(U32.and(common, bit), 0), U32.is_ne(U32.and(occupied, bit), 0),
    U32.is_ne(U32.shrn(occupied, 1n+row), 0)}

def flag(bit: Bool) -> Nat:
  match bit:
    case False{}: 0n
    case True{}: 1n

type Bins<-D: Data> is Data:
  Bins{zero: D, one: D, two: D, three: D}

def bin(~D: Data, residue: Nat, values: Bins<D>) -> D:
  match residue values:
    case 0n Bins{a, b, c, d}: a
    case 1n Bins{a, b, c, d}: b
    case 2n Bins{a, b, c, d}: c
    case _ Bins{a, b, c, d}: d

def zero_bins(~D: Data, +zero: D) -> Bins<D>:
  Bins{zero, zero, zero, zero}

def record(legal: Bool, residue: Nat, weight: Nat, values: Bins<Nat>) -> Bins<Nat>:
  match legal residue values:
    case False{} _ saved: saved
    case True{} 0n Bins{a, b, c, d}: Bins{Nat.add(a, weight), b, c, d}
    case True{} 1n Bins{a, b, c, d}: Bins{a, Nat.add(b, weight), c, d}
    case True{} 2n Bins{a, b, c, d}: Bins{a, b, Nat.add(c, weight), d}
    case True{} _ Bins{a, b, c, d}: Bins{a, b, c, Nat.add(d, weight)}

def nonempty(+width: Nat, +modulus: Nat, +chosen: Nat, +weight: Nat, row: Row, values: Bins<Nat>) -> Bins<Nat>:
  Row{empty, one, +full, +occupied, above} = row
  zero_first = record(Bool.and(empty, allows_row(width, chosen, full, occupied, True{})),
    Nat.mod(chosen, modulus), weight, values)
  record(Bool.and(one, allows_row(width, 1n+chosen, full, occupied, True{})),
    Nat.mod(1n+chosen, modulus), weight, zero_first)

# Each weight counts choices in the untouched columns only.
def coefficients(left: Nat, +chosen: Nat, +weight: Nat, +width: Nat, +modulus: Nat, +row: Row,
  values: Bins<Nat>) -> Bins<Nat>:
  match left:
    case 0n: nonempty(width, modulus, chosen, weight, row, values)
    case 1n++k:
      coefficients(k, 1n+chosen, Factors.next_choose(weight, 1n+k, chosen), width, modulus, row,
        nonempty(width, modulus, chosen, weight, row, values))

# A residue bucket can have more choices than a single binomial coefficient.
# Split it before scaling so each factor remains at most 1024.
def scale_parts(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, +value: D, parts: Nat & Nat) -> D:
  (high, low) = parts
  add(scale(low, value), scale(1024n, scale(high, value)))

def weighted(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, +factor: Nat, value: D, small: Bool) -> D:
  match small:
    case True{}: scale(factor, value)
    case False{}: scale_parts(~D, ~add, ~scale, value, Nat.divmod(factor, 1024n))

def times(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, +factor: Nat, value: D) -> D:
  weighted(~D, ~add, ~scale, factor, value, Nat.is_lt(factor, 1024n))

def dot_four(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, source: Bins<D>, a: Nat, b: Nat, c: Nat, d: Nat) -> D:
  Bins{w, x, y, z} = source
  add(add(times(~D, ~add, ~scale, a, w), times(~D, ~add, ~scale, b, x)),
    add(times(~D, ~add, ~scale, c, y), times(~D, ~add, ~scale, d, z)))

def convolve(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, modulus: Nat, +source: Bins<D>, weights: Bins<Nat>, +zero: D) ->
  Bins<D>:
  match modulus weights:
    case 1n Bins{a, b, c, d}:
      Bins{times(~D, ~add, ~scale, a, bin(~D, 0n, source)), zero, zero, zero}
    case 2n Bins{+a, +b, c, d}:
      Bins{add(times(~D, ~add, ~scale, a, bin(~D, 0n, source)), times(~D, ~add, ~scale, b, bin(~D, 1n, source))),
        add(times(~D, ~add, ~scale, b, bin(~D, 0n, source)), times(~D, ~add, ~scale, a, bin(~D, 1n, source))), zero, zero}
    case _ Bins{+a, +b, +c, +d}:
      Bins{dot_four(~D, ~add, ~scale, source, a, d, c, b),
        dot_four(~D, ~add, ~scale, source, b, a, d, c),
        dot_four(~D, ~add, ~scale, source, c, b, a, d),
        dot_four(~D, ~add, ~scale, source, d, c, b, a)}

def may_be_empty(row: Row) -> Bool:
  Row{allow_zero, allow_one, full, occupied, above} = row
  Bool.and(allow_zero, Bool.not(occupied))

def admit_leading(~D: Data, ~add: D -> D -> D, leading: Bool, values: Bins<D>, unit: D) -> Bins<D>:
  match leading values:
    case False{} saved: saved
    case True{} Bins{a, b, c, d}: Bins{add(a, unit), b, c, d}

type Totals<-D: Data> is Data:
  Totals{leading: Bool, nonempty: Bins<D>}

def advance(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, +suffix: Nat, +modulus: Nat, +row: Row,
  state: Totals<D>, zero: D, one: D) -> Totals<D>:
  Totals{+leading, started} = state
  Totals{Bool.and(leading, may_be_empty(row)),
    convolve(~D, ~add, ~scale, modulus, admit_leading(~D, ~add, leading, started, one),
      coefficients(suffix, 0n, 1n, 1n+suffix, modulus, row, zero_bins(~Nat, 0n)), zero)}

def scan(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, rows: Nat, +suffix: Nat, +modulus: Nat,
  +ones: U32, +zeros: U32, +common: U32, +occupied: U32, state: Totals<D>, +zero: D, +one: D) -> Totals<D>:
  match rows:
    case 0n: state
    case 1n++k:
      next = advance(~D, ~add, ~scale, suffix, modulus, row_masks(k, ones, zeros, common, occupied), state, zero, one)
      scan(~D, ~add, ~scale, k, suffix, modulus, ones, zeros, common, occupied, next, zero, one)

def finish(~D: Data, ~add: D -> D -> D, need: Nat, state: Totals<D>, one: D) -> D:
  Totals{leading, started} = state
  bin(~D, need, admit_leading(~D, ~add, leading, started, one))

def count(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~lift: Nat -> D,
  rows: Nat, suffix: Nat, modulus: Nat, need: Nat, ones: U32, zeros: U32, common: U32, occupied: U32) -> D:
  +zero = lift(0n)
  +one = lift(1n)
  finish(~D, ~add, need,
    scan(~D, ~add, ~scale, rows, suffix, modulus, ones, zeros, common, occupied,
      Totals{True{}, zero_bins(~D, zero)}, zero, one), one)
