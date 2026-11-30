import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCounting.bend as Count

# 82. Exact subtraction for a stateful filter

def keep_state(~D: Data, ~base: D -> Bool, ~drop: D -> Bool, +state: D) -> Bool:
  Bool.and(base(state), Bool.not(drop(state)))

def count_of(~D: Data, ~step: Nat -> D -> Bool -> D, ~accept: D -> Bool, +n: Nat, state: D) -> Nat:
  Codec.count(n, Count.expand(~D, ~step, ~accept, n, state))

# Guarantees: a counted state machine with an inductive terminal-subset invariant partitions every admitted suffix into removed and retained cases.
# Why it matters: other exclusion families can reuse one subtraction proof without building an executable decision tree.
law codec_state_difference_partition:
  for ~D: Data
  for ~step: Nat -> D -> Bool -> D
  for ~base: D -> Bool
  for ~drop: D -> Bool
  for ~Valid: Nat -> D -> Data
  for ~descend: @+n: Nat -> @+state: D -> @+bit: Bool -> Valid(1n+n, state) -> Valid(n, step(n, state, bit))
  for ~inside: @+state: D -> Valid(0n, state) -> {drop(state) == True{} : Bool} -> {base(state) == True{} : Bool}
  for +n: Nat
  for +state: D
  for +valid: Valid(n, state)
  {count_of(~D, ~step, ~base, n, state) == Nat.add(
    count_of(~D, ~step, ~drop, n, state),
    count_of(~D, ~step, ~(state => keep_state(~D, ~base, ~drop, state)), n, state)) : Nat}
