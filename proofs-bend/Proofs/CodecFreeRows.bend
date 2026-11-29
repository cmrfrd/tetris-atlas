import Base
import ./Arithmetic.bend as N
import ./CodecBinomialLaws.bend as Binomial
import ./CodecRowSweep.bend as SweepProof
import ./CodecRowSweepLaws.bend as Sweep
import ./CodecFreeRowsLaws.bend as Laws
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Scalar

def Laws.codec_free_row_coefficients_exact(spare, chosen, width, modulus, row, values):
  match spare:
    case 0n: {==}
    case 1n++k:
      +w = Binomial.choices(chosen, 1n+k)
      +next = Free.nonempty(width, modulus, chosen, w, row, values)
      %Equal.sym(Nat, Factors.next_choose(w, 1n+k, chosen), Binomial.choices(1n+chosen, k),
        Sweep.codec_row_sweep_choose_exact(chosen, k)) :
        {Free.coefficients(k, 1n+chosen, _, width, modulus, row, next) ==
          Laws.exact_coefficients(k, 1n+chosen, width, modulus, row, next) : Free.Bins<Nat>}
      Laws.codec_free_row_coefficients_exact(k, 1n+chosen, width, modulus, row, next)

def or_false(value: Bool) -> {Bool.or(value, False{}) == value : Bool}:
  match value:
    case False{}: {==}
    case True{}: {==}

def empty_gate(+suffix: Nat, full: Bool, above: Bool) ->
  {Free.allows_row(1n+suffix, 0n, full, False{}, above) ==
    Bool.or(Free.allows_row(1n+suffix, 0n, full, False{}, True{}),
      Bool.and(Bool.not(above), Bool.and(Bool.not(False{}), Nat.is_eq(0n, 0n)))) : Bool}:
  match full above:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def Laws.codec_free_row_gate_exact(suffix, filled, full, seen, above):
  match filled seen above:
    case 0n False{} b: empty_gate(suffix, full, b)
    case 0n True{} False{}:
      Equal.sym(Bool, Bool.or(Free.allows_row(1n+suffix, 0n, full, True{}, True{}), False{}),
        Free.allows_row(1n+suffix, 0n, full, True{}, True{}), or_false(Free.allows_row(1n+suffix, 0n, full, True{}, True{})))
    case 0n True{} True{}:
      Equal.sym(Bool, Bool.or(Free.allows_row(1n+suffix, 0n, full, True{}, True{}), False{}),
        Free.allows_row(1n+suffix, 0n, full, True{}, True{}), or_false(Free.allows_row(1n+suffix, 0n, full, True{}, True{})))
    case 1n++k False{} False{}:
      +valid = Free.allows_row(1n+suffix, 1n+k, full, False{}, True{})
      Equal.sym(Bool, Bool.or(valid, False{}), valid, or_false(valid))
    case 1n++k False{} True{}:
      +valid = Free.allows_row(1n+suffix, 1n+k, full, False{}, True{})
      Equal.sym(Bool, Bool.or(valid, False{}), valid, or_false(valid))
    case 1n++k True{} False{}:
      +valid = Free.allows_row(1n+suffix, 1n+k, full, True{}, True{})
      Equal.sym(Bool, Bool.or(valid, False{}), valid, or_false(valid))
    case 1n++k True{} True{}:
      +valid = Free.allows_row(1n+suffix, 1n+k, full, True{}, True{})
      Equal.sym(Bool, Bool.or(valid, False{}), valid, or_false(valid))

def Laws.codec_free_row_convolve_four_exact(values, weights):
  Free.Bins{w, x, y, z} = values
  Free.Bins{a, b, c, d} = weights
  {==}

def Laws.codec_free_row_finish_exact(need, leading, values):
  match need leading values:
    case r False{} Free.Bins{+a, +b, +c, +d}:
      +mass = Free.bin(~Nat, r, Free.Bins{a, b, c, d})
      Equal.sym(Nat, Nat.add(mass, 0n), mass, N.add_zero(mass))
    case 0n True{} Free.Bins{a, b, c, d}: {==}
    case 1n True{} Free.Bins{a, +b, c, d}: Equal.sym(Nat, Nat.add(b, 0n), b, N.add_zero(b))
    case 2n True{} Free.Bins{a, b, +c, d}: Equal.sym(Nat, Nat.add(c, 0n), c, N.add_zero(c))
    case 3n+k True{} Free.Bins{a, b, c, +d}: Equal.sym(Nat, Nat.add(d, 0n), d, N.add_zero(d))
