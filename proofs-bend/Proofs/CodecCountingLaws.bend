import Base
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecCounting.bend as F

# 25. Count-driven dense rank and select

# Guarantees: any suffix count function with the base and sum equations equals the independent expansion count.
# Why it matters: algebraic formulas and table lookups can be substituted by proving local count identities.
law codec_count_equation_exact:
  for ~D: Data
  for ~step: Nat -> D -> Bool -> D
  for ~accept: D -> Bool
  for ~count: Nat -> D -> Nat
  for ~leaf: @+state: D -> {count(0n, state) == C.size(accept(state)) : Nat}
  for ~fork: @+n: Nat -> @+state: D ->
    {count(1n+n, state) == Nat.add(count(n, step(n, state, False{})), count(n, step(n, state, True{}))) : Nat}
  for +n: Nat
  for +state: D
  {count(n, state) == C.count(n, F.expand(~D, ~step, ~accept, n, state)) : Nat}

# Guarantees: exact suffix counts give the same full rank result as the scalar reference tree.
# Why it matters: the choice of algebraic or table-backed counts cannot change persisted IDs.
law codec_count_rank_exact:
  for ~D: Data
  for ~step: Nat -> D -> Bool -> D
  for ~accept: D -> Bool
  for ~count: Nat -> D -> Nat
  for ~exact: @+n: Nat -> @+state: D -> {count(n, state) == C.count(n, F.expand(~D, ~step, ~accept, n, state)) : Nat}
  for +n: Nat
  for +state: D
  for +word: Word(n)
  {F.rank(~D, ~step, ~accept, ~count, n, state, word) == C.rank(n, F.expand(~D, ~step, ~accept, n, state), word) : Maybe<&2, Nat>}

# Guarantees: exact suffix counts give the same selected word or rejection as the scalar reference tree.
# Why it matters: the count function preserves all valid and out-of-range query behavior.
law codec_count_select_exact:
  for ~D: Data
  for ~step: Nat -> D -> Bool -> D
  for ~accept: D -> Bool
  for ~count: Nat -> D -> Nat
  for ~exact: @+n: Nat -> @+state: D -> {count(n, state) == C.count(n, F.expand(~D, ~step, ~accept, n, state)) : Nat}
  for +n: Nat
  for +state: D
  for +id: Nat
  {F.select(~D, ~step, ~accept, ~count, n, state, id) == C.select(n, F.expand(~D, ~step, ~accept, n, state), id) : Maybe<&2, Word(n)>}
