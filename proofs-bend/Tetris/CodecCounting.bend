# Dense rank and select from a transition, a terminal rule, and a suffix
# count function. The query path holds no decision tree.
import Base
import ./BoardCodec.bend as C

def rank(~D: Data, ~step: Nat -> D -> Bool -> D, ~accept: D -> Bool, ~count: Nat -> D -> Nat,
  +n: Nat, +state: D, word: Word(n)) -> Maybe<&2, Nat>:
  match n word:
    case 0n WNil{}: C.leaf_rank(accept(state))
    case 1n+k WCon{False{}, tail}: rank(~D, ~step, ~accept, ~count, k, step(k, state, False{}), tail)
    case 1n+k WCon{True{}, tail}:
      C.offset(count(k, step(k, state, False{})), rank(~D, ~step, ~accept, ~count, k, step(k, state, True{}), tail))

def select(~D: Data, ~step: Nat -> D -> Bool -> D, ~accept: D -> Bool, ~count: Nat -> D -> Nat,
  +n: Nat, +state: D, index: Nat) -> Maybe<&2, Word(n)>:
  match n:
    case 0n: C.leaf_select(accept(state), index)
    case 1n+k:
      +zero = step(k, state, False{})
      C.select_branch(k, C.route(count(k, zero), index),
        i => select(~D, ~step, ~accept, ~count, k, zero, i),
        i => select(~D, ~step, ~accept, ~count, k, step(k, state, True{}), i))

# This expansion specifies the language and the ID order in the laws.
def expand(~D: Data, ~step: Nat -> D -> Bool -> D, ~accept: D -> Bool, +n: Nat, +state: D) -> C.Table<n>:
  match n:
    case 0n: C.leaf(accept(state))
    case 1n+k:
      C.fork(k, expand(~D, ~step, ~accept, k, step(k, state, False{})), expand(~D, ~step, ~accept, k, step(k, state, True{})))
