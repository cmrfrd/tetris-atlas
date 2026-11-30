import Base
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecDigits.bend as Digits
import ./CodecDigitsLaws.bend as Values
import ../Tetris/CodecRowSweep.bend as Sweep

# 73. Unrestricted row-transfer arithmetic

# Guarantees: interpreting the output of the actual unrestricted row scan gives the scalar count whenever its lift, addition, and scaling preserve values.
# Why it matters: both codec backends can share one numerical count argument, including the leading-empty history and residue scan.
law codec_free_row_count_arithmetic_exact:
  for ~D: Data
  for ~add: D -> D -> D
  for ~scale: Nat -> D -> D
  for ~lift: Nat -> D
  for ~value: D -> Nat
  for ~add_ok: @+a: D -> @+b: D -> {value(add(a, b)) == Nat.add(value(a), value(b)) : Nat}
  for ~scale_ok: @+factor: Nat -> @+mass: D -> {value(scale(factor, mass)) == Nat.mul(factor, value(mass)) : Nat}
  for ~lift_ok: @+n: Nat -> {value(lift(n)) == n : Nat}
  for +rows: Nat
  for +suffix: Nat
  for +modulus: Nat
  for +need: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  {value(Free.count(~D, ~add, ~scale, ~lift, rows, suffix, modulus, need, ones, zeros, common, occupied)) ==
    Free.count(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, ~Sweep.scalar, rows, suffix, modulus, need, ones, zeros, common, occupied) : Nat}


# Guarantees: the wide unrestricted scan and the scalar unrestricted scan have the same natural count at every split radix.
# Why it matters: the optimized partitioned multiplier and scalar lift can be used through the entire unrestricted scan.
law codec_free_row_wide_at_matches_scalar:
  for ~lower: Nat
  for ~upper: Nat
  for +rows: Nat
  for +suffix: Nat
  for +modulus: Nat
  for +need: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  {Values.value(Digits.radix_at(upper, lower), Free.count(~Digits.Number,
      ~a => b => Digits.add_at(Digits.radix_at(upper, lower), a, b),
      ~f => a => Digits.scale_weight_at(lower, upper, f, a),
      ~a => Digits.from_nat_at(Digits.radix_at(upper, lower), a),
      rows, suffix, modulus, need, ones, zeros, common, occupied)) ==
    Free.count(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, ~Sweep.scalar, rows, suffix, modulus, need, ones, zeros, common, occupied) : Nat}
