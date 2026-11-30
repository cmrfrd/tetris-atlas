import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ./CodecExclusionReference.bend as Reference

# 83. Native skip counts for a counted exclusion automaton

# Guarantees: an exact exclusion counter yields the reference rejection or number of excluded words preceding the query.
# Why it matters: native encoding only walks one suffix and can derive the one-branch count by subtraction.
law codec_native_exclusion_walk_exact:
  for ~D: Data
  for ~step: D -> Bool -> D
  for ~accept: D -> Bool
  for ~mass: D -> Nat
  for ~Valid: Nat -> D -> Data
  for ~descend: @+n: Nat -> @+state: D -> @+bit: Bool -> Valid(1n+n, state) -> Valid(n, step(state, bit))
  for ~exact: @+n: Nat -> @+state: D -> Valid(n, state) -> {mass(state) == Reference.count(~D, ~step, ~accept, n, state) : Nat}
  for +n: Nat
  for +state: D
  for +word: Word(n)
  for +valid: Valid(n, state)
  {Filter.earlier_with(~D, ~step, ~mass, n, state, mass(state), word) ==
    Reference.reference(n, Reference.tree(~D, ~step, ~accept, n, state), word) : Filter.Earlier}

type Rooted<-D: Data, -at: @+p: Nat -> Word(p) -> D, -width: Nat, -remaining: Nat, -state: D> is Data:
  Rooted{length: Nat, prefix: Word(length), fits: {Nat.add(length, remaining) == width : Nat},
    same: {at(length, prefix) == state : D}}
