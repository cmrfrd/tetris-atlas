import Base
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecArithmetic.bend as A
import ../Tetris/CodecHoleFree.bend as H

# 26. Arithmetic zero-hole suffix counts

def masses(+n: Nat, layer: H.Layer<n>) -> A.Counts:
  H.Layer{dead, even, odd, need_even, need_odd} = layer
  A.Counts{C.count(n, even), C.count(n, odd), C.count(n, need_even), C.count(n, need_odd)}

# Guarantees: arithmetic height parity equals the reference toggle for every natural height.
# Why it matters: fixing a column height can update parity without a loop over its rows.
law codec_arithmetic_height_parity:
  for +rows: Nat
  {A.odd_rows(rows) == H.parity(rows) : Bool}

# Guarantees: all four count-only suffix modes equal the corresponding shared tree masses.
# Why it matters: the counts can be built and stored without retaining a decision table.
law codec_arithmetic_boundary_exact:
  for +columns: Nat
  for +rows: Nat
  {A.counts(A.build(columns, rows)) == masses(Nat.mul(columns, rows), H.layers(columns, rows)) : A.Counts}

# Guarantees: the table-free four-count recursion returns exactly the root state of the existing suffix builder.
# Why it matters: callers can obtain the complete parity/empty profile without retaining any Suffixes chain.
law codec_arithmetic_count_only_exact:
  for +columns: Nat
  for +rows: Nat
  {A.count_only(columns, rows) == A.counts(A.build(columns, rows)) : A.Counts}

# Guarantees: the root cursor reports the same exact number of dense IDs as the shared hole-free compiler.
# Why it matters: the count-only path preserves exact capacity without evaluating the reference graph.
law codec_arithmetic_root_count:
  for +columns: Nat
  for +rows: Nat
  {A.count(Nat.mul(columns, rows), A.initial(columns, rows)) == C.count(Nat.mul(columns, rows), H.build(columns, rows)) : Nat}
