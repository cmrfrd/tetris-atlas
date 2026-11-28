import Base
import ../Tetris/CodecModular.bend as M

# 27. Modular zero-hole height groups

def scan(+rows: Nat, +weights: M.Bins) -> Nat:
  match rows:
    case 0n: 0n
    case 1n+r: Nat.add(M.lookup(weights, 0n), scan(r, M.rotate(weights)))

# Guarantees: the closed-form sum equals one weight per positive height in its cyclic order.
# Why it matters: rank can skip full groups of heights while preserving the exact prefix mass.
law codec_modular_grouped_exact:
  for +rows: Nat
  for +weights: M.Bins
  {M.positive_count(rows, weights) == scan(rows, weights) : Nat}
