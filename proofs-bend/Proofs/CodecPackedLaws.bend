import Base
import ../Tetris/CodecPacked.bend as P
import ../Tetris/BoardCodec.bend as C

# 29. Packed codec links

# Guarantees: a low address smaller than the radix and a high address unpack exactly.
# Why it matters: packing two links into one slot preserves the branch addresses.
law codec_packed_links_exact:
  for +quota: Nat
  for +zero: Nat
  for +one: Nat
  for fits: {Nat.is_le(zero, quota) == True{} : Bool}
  {Nat.divmod(P.join_links(1n+quota, zero, one), 1n+quota) == (one, zero) : Nat & Nat}

def rank_at(-n: Nat, bit: Bool, word: Word(n), offset: Nat, array: Array<P.Slot>, zero_count: Nat, zero: Nat, one: Nat,
  next: Nat -> Nat -> Array<P.Slot> -> Word(n) -> Array<P.Slot> & Maybe<&2, Nat>) -> Array<P.Slot> & Maybe<&2, Nat>:
  match bit:
    case False{}: next(zero, offset, array, word)
    case True{}: next(one, Nat.add(offset, zero_count), array, word)

def select_at(-n: Nat, route: C.Route, array: Array<P.Slot>, zero: Nat, one: Nat,
  next: Nat -> Nat -> Array<P.Slot> -> Array<P.Slot> & Maybe<&2, Word(n)>) ->
  Array<P.Slot> & Maybe<&2, Word(1n+n)>:
  match route:
    case C.GoZero{id}: P.prepend_result(n, False{}, next(zero, id, array))
    case C.GoOne{id}: P.prepend_result(n, True{}, next(one, id, array))

# Guarantees: a packed rank step follows the same address and accumulates the same offset as explicit links.
# Why it matters: the packed step preserves the branch contribution to each rank.
law codec_packed_rank_edge_exact:
  for -n: Nat
  for +bit: Bool
  for tail: Word(n)
  for offset: Nat
  for array: Array<P.Slot>
  for zero_count: Nat
  for +zero: Nat
  for +one: Nat
  for next: Nat -> Nat -> Array<P.Slot> -> Word(n) -> Array<P.Slot> & Maybe<&2, Nat>
  for fits: {Nat.is_le(zero, 16777215n) == True{} : Bool}
  {P.rank_edge(n, bit, tail, offset, array, zero_count, P.join_links(P.radix(), zero, one), next) ==
    rank_at(n, bit, tail, offset, array, zero_count, zero, one, next) : Array<P.Slot> & Maybe<&2, Nat>}

# Guarantees: a packed select step follows the same address and passes the same local ID as explicit links.
# Why it matters: the selected bit and recursive ID agree at both sides of the zero-interval boundary.
law codec_packed_select_edge_exact:
  for +n: Nat
  for route: C.Route
  for array: Array<P.Slot>
  for +zero: Nat
  for +one: Nat
  for next: Nat -> Nat -> Array<P.Slot> -> Array<P.Slot> & Maybe<&2, Word(n)>
  for fits: {Nat.is_le(zero, 16777215n) == True{} : Bool}
  {P.take_route(n, route, P.join_links(P.radix(), zero, one), array, next) ==
    select_at(n, route, array, zero, one, next) : Array<P.Slot> & Maybe<&2, Word(1n+n)>}

# Guarantees: two bounded addresses encode at most the value of the two maximal addresses.
# Why it matters: the 24-bit addresses fit in one 48-bit native natural.
law codec_packed_links_bound:
  for +quota: Nat
  for +zero: Nat
  for +one: Nat
  for z_fit: {Nat.is_le(zero, quota) == True{} : Bool}
  for o_fit: {Nat.is_le(one, quota) == True{} : Bool}
  {Nat.is_le(P.join_links(1n+quota, zero, one), P.join_links(1n+quota, quota, quota)) == True{} : Bool}
