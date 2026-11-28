import Base
import ./BoardCodecLaws.bend as Rank
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecPrefix.bend as P

# 22. Codec equivalence and optimization bounds

def same_bit(a: Bool, b: Bool) -> Bool:
  match a:
    case False{}: Bool.not(b)
    case True{}: b

def same_leaves(+length: Nat, left: C.Table<length>, right: C.Table<length>) -> Bool:
  match length left right:
    case 0n C.Table{ac, a} C.Table{bc, b}: same_bit(a, b)
    case 1n+n C.Table{ac, C.Fork{az, ao}} C.Table{bc, C.Fork{bz, bo}}:
      Bool.and(same_leaves(n, az, bz), same_leaves(n, ao, bo))

# Guarantees: any two counted full trees of the same length with the same leaf labels are equal.
# Why it matters: a reduced graph can preserve all dense IDs by preserving the fixed-order language and its counts.
law codec_counted_language_unique:
  for +n: Nat
  for +left: C.Table<n>
  for +right: C.Table<n>
  for left_ok: Rank.Counted(n, left)
  for right_ok: Rank.Counted(n, right)
  for shared: {same_leaves(n, left, right) == True{} : Bool}
  {left == right : C.Table<n>}

# Guarantees: ranking with a cached prefix entry gives the same ID or rejection as ranking the complete word.
# Why it matters: optimized prefix tables must preserve existing IDs even at prefix boundaries.
law codec_prefix_rank_exact:
  for +p: Nat
  for +n: Nat
  for +table: C.Table<Nat.add(p, n)>
  for +prefix: Word(p)
  for +tail: Word(n)
  {P.rank_tail(n, P.entry(p, n, table, prefix), tail) ==
    C.rank(Nat.add(p, n), table, P.join(p, n, prefix, tail)) : Maybe<&2, Nat>}

# Guarantees: the remaining table at a cached prefix still has exact counts.
# Why it matters: its dense interval can be decoded independently of the skipped branch levels.
law codec_prefix_counts_exact:
  for +p: Nat
  for +n: Nat
  for +table: C.Table<Nat.add(p, n)>
  for +prefix: Word(p)
  for checked: Rank.Counted(Nat.add(p, n), table)
  Rank.Counted(n, P.suffix(n, P.entry(p, n, table, prefix)))

# Guarantees: decoding a suffix ID and putting back the cached prefix agrees with global decoding at the shifted ID.
# Why it matters: a successful local decode is a successful decode of the original board with the same dense ID.
law codec_prefix_select_exact:
  for +p: Nat
  for +n: Nat
  for +table: C.Table<Nat.add(p, n)>
  for +prefix: Word(p)
  for +tail: Word(n)
  for +local: Nat
  for counted: Rank.Counted(Nat.add(p, n), table)
  for decoded: {C.select(n, P.suffix(n, P.entry(p, n, table, prefix)), local) == Some{tail} : Maybe<&2, Word(n)>}
  {C.select(Nat.add(p, n), table, Nat.add(P.base(n, P.entry(p, n, table, prefix)), local)) ==
    Some{P.join(p, n, prefix, tail)} : Maybe<&2, Word(Nat.add(p, n))>}

# Guarantees: if the entire dense interval fits the numeric capacity, each successful rank fits.
# Why it matters: choosing the smallest fixed-width integer is safe once its capacity covers the count.
law codec_dense_capacity_sufficient:
  for +n: Nat
  for +table: C.Table<n>
  for +board: Word(n)
  for +id: Nat
  for +capacity: Nat
  for counted: Rank.Counted(n, table)
  for fits: {Nat.is_le(C.count(n, table), capacity) == True{} : Bool}
  for ranked: {C.rank(n, table, board) == Some{id} : Maybe<&2, Nat>}
  {Nat.is_lt(id, capacity) == True{} : Bool}

# Guarantees: if a numeric capacity is smaller than the dense interval, the first overflowing ID has an admitted board.
# Why it matters: every smaller fixed-width capacity loses an ID that the unchanged codec must represent.
law codec_dense_capacity_necessary:
  for +n: Nat
  for +table: C.Table<n>
  for +capacity: Nat
  for counted: Rank.Counted(n, table)
  for too_small: {Nat.is_lt(capacity, C.count(n, table)) == True{} : Bool}
  exs board: Word(n)
  {C.rank(n, table, board) == Some{capacity} : Maybe<&2, Nat>}

# Guarantees: logically restoring omitted prefix bits doubles the count at each omitted level.
# Why it matters: graph reduction may remove an irrelevant decision, but counting must retain both assignments of that bit.
law codec_skip_mass_exact:
  for +p: Nat
  for +n: Nat
  for +table: C.Table<n>
  {C.count(Nat.add(p, n), P.repeat(p, n, table)) == P.copies(p, C.count(n, table)) : Nat}

# Guarantees: restoring omitted prefix bits above a counted suffix gives a counted full tree.
# Why it matters: lifting a reduced graph to the reference preserves every count invariant.
law codec_skip_counted:
  for +p: Nat
  for +n: Nat
  for +table: C.Table<n>
  for checked: Rank.Counted(n, table)
  Rank.Counted(Nat.add(p, n), P.repeat(p, n, table))

# Guarantees: for every omitted-bit prefix, the logical traversal returns the same suffix and its exact weighted rank offset.
# Why it matters: removing equal-child decisions must preserve the dense ID, including the ranks of the skipped bit assignments.
law codec_skip_prefix_exact:
  for +p: Nat
  for +n: Nat
  for +table: C.Table<n>
  for +prefix: Word(p)
  {P.entry(p, n, P.repeat(p, n, table), prefix) ==
    P.At{P.repeated_base(p, C.count(n, table), prefix), table} : P.Jump<n>}
