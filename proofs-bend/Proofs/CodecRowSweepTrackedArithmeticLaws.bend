import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecDigits.bend as Digits
import ./Bits.bend as Bits
import ./CodecDigitsLaws.bend as Values
import ./CodecRowSweepScanLaws.bend as Scan
import ./CodecRowSweepTrackedLaws.bend as Tracked

# 324. Scalar and wide tracked coefficient arithmetic

# Guarantees: the actual scalar tracked count path computes the natural coefficient recurrence.
# Why it matters: its arithmetic and zero test require no per-coefficient premises.
law codec_row_sweep_tracked_scalar_exact:
  for +rows: Nat
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +need: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  for scope: {Nat.is_le(Scan.depth(suffix,cap,modulus_tail),31n) == True{} : Bool}
  for capacity: {Nat.is_le(Scan.sized(suffix,cap,modulus_tail),Bits.word_range(Scan.depth(suffix,cap,modulus_tail))) == True{} : Bool}
  for need_ok: {Nat.is_le(need,modulus_tail) == True{} : Bool}
  {Sweep.count_rows(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar_scale,~Sweep.scalar_zero,~Sweep.scalar,True{},
    rows,Sweep.Limits{suffix,cap,1n+modulus_tail},need,ones,zeros,common,occupied) ==
    Tracked.count(rows,suffix,cap,modulus_tail,need,ones,zeros,common,occupied) : Nat}

# Guarantees: the wide tracked count has exactly the same numeric value at every positive factored radix.
# Why it matters: the optimized coefficient representation implements the same row-count recurrence.
law codec_row_sweep_tracked_wide_at_exact:
  for ~lower: Nat
  for ~upper: Nat
  for +rows: Nat
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +need: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  for scope: {Nat.is_le(Scan.depth(suffix,cap,modulus_tail),31n) == True{} : Bool}
  for capacity: {Nat.is_le(Scan.sized(suffix,cap,modulus_tail),Bits.word_range(Scan.depth(suffix,cap,modulus_tail))) == True{} : Bool}
  for need_ok: {Nat.is_le(need,modulus_tail) == True{} : Bool}
  {Values.value(Digits.radix_at(upper,lower),Sweep.count_rows(~Digits.Number,
      ~a => b => Digits.add_factored(upper,lower,a,b),
      ~f => a => Digits.scale_at(Digits.radix_at(upper,lower),f,a),
      ~f => a => Digits.scale_weight_at(lower,upper,f,a),~Digits.is_zero,
      ~a => Digits.from_nat_at(Digits.radix_at(upper,lower),a),True{},
      rows,Sweep.Limits{suffix,cap,1n+modulus_tail},need,ones,zeros,common,occupied)) ==
    Tracked.count(rows,suffix,cap,modulus_tail,need,ones,zeros,common,occupied) : Nat}
