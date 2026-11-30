import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCounting.bend as Counting
import ../Tetris/CodecCapGap.bend as Gap
import ../Tetris/CodecCapPrefix.bend as Prefix

# 53. Exact counts at every fixed-bucket prefix

def suffix_cells(rows: Nat, suffix: Prefix.Suffix) -> Nat:
  Prefix.Suffix{columns, roles, odd, need_empty} = suffix
  Nat.mul(columns, rows)

def unread(+rows: Nat, +hole: Nat, +n: Nat, scan: Prefix.Scan) -> Data:
  match scan:
    case Prefix.Boundary{suffix}: {suffix_cells(rows, suffix) == n : Nat}
    case Prefix.OpenOrdinary{0n, _}: Empty
    case Prefix.OpenOrdinary{1n+r, suffix}: {1n+Nat.add(r, suffix_cells(rows, suffix)) == n : Nat}
    case Prefix.FilledOrdinary{0n, _}: Empty
    case Prefix.FilledOrdinary{1n+r, suffix}: {1n+Nat.add(r, suffix_cells(rows, suffix)) == n : Nat}
    case Prefix.Cap{Gap.Above{a}, suffix}: {1n+Nat.add(Nat.add(a, hole), suffix_cells(rows, suffix)) == n : Nat}
    case Prefix.Cap{Gap.Solid{0n}, _}: Empty
    case Prefix.Cap{Gap.Solid{1n+r}, suffix}: {1n+Nat.add(r, suffix_cells(rows, suffix)) == n : Nat}
    case Prefix.Cap{Gap.Gapped{0n, _}, _}: Empty
    case Prefix.Cap{Gap.Gapped{1n+r, _}, suffix}: {1n+Nat.add(r, suffix_cells(rows, suffix)) == n : Nat}
    case Prefix.Cap{Gap.CapDead{}, _}: Empty
    case Prefix.Dead{}: Unit

def step_at(n: Nat, cursor: Prefix.Cursor, bit: Bool) -> Prefix.Cursor:
  Prefix.step(cursor, bit)

def tree(+n: Nat, cursor: Prefix.Cursor) -> Codec.Table<n>:
  Counting.expand(~Prefix.Cursor, ~step_at, ~Prefix.accept, n, cursor)

# Guarantees: every step of the fixed-bucket cursor consumes one cell of its correctly sized suffix or rejects the prefix.
# Why it matters: the local split and terminal laws apply at exactly the remaining word length.
law codec_cap_prefix_unread_step:
  for +rows: Nat
  for +hole: Nat
  for +fits: {Nat.is_le(2n+hole, rows) == True{} : Bool}
  for +n: Nat
  for +scan: Prefix.Scan
  for +live: unread(rows, hole, 1n+n, scan)
  for bit: Bool
  unread(rows, hole, n, Prefix.scan_step(rows, hole, scan, bit))

# Guarantees: for any fixed-bucket cursor at its correct remaining length, its computed mass equals the number of accepted completions.
# Why it matters: a prefix count is exact independently of the selected path or the number of unread bits.
law codec_cap_prefix_count_exact:
  for +rows: Nat
  for +hole: Nat
  for +n: Nat
  for +scan: Prefix.Scan
  for +fits: {Nat.is_le(2n+hole, rows) == True{} : Bool}
  for +live: unread(rows, hole, n, scan)
  {Prefix.scan_mass(hole, scan) == Codec.count(n, tree(n, Prefix.Cursor{rows, hole, scan})) : Nat}

def read_prefix(+p: Nat, +rows: Nat, +hole: Nat, +scan: Prefix.Scan, prefix: Word(p)) -> Prefix.Scan:
  match p prefix:
    case 0n WNil{}: scan
    case 1n+k WCon{bit, tail}: read_prefix(k, rows, hole, Prefix.scan_step(rows, hole, scan, bit), tail)

# At the role cell, split columns interpret the bit in the opposite way.
def role_bit(at_role: Bool, split: Bool, bit: Bool) -> Bool:
  match at_role:
    case False{}: bit
    case True{}: Prefix.split_bit(split, bit)

def step_mode(split: Bool, rows: Nat, hole: Nat, +scan: Prefix.Scan, bit: Bool) -> Prefix.Scan:
  Prefix.scan_step(rows, hole, scan, role_bit(Prefix.split_flip(scan), split, bit))

def read_mode(+p: Nat, +split: Bool, +rows: Nat, +hole: Nat, +scan: Prefix.Scan, word: Word(p)) -> Prefix.Scan:
  match p word:
    case 0n WNil{}: scan
    case 1n+k WCon{bit, tail}: read_mode(k, split, rows, hole, step_mode(split, rows, hole, scan, bit), tail)

def scan_of(cursor: Prefix.Cursor) -> Prefix.Scan:
  Prefix.Cursor{_, _, scan} = cursor
  scan

def initial_scan(rows: Nat, hole: Nat, columns: Nat) -> Prefix.Scan:
  scan_of(Prefix.start(rows, hole, columns))

# Guarantees: at any bit prefix of the actual initial cursor, its mass equals the number of suffixes the bucket accepts.
# Why it matters: the production bit walker can skip a whole prefix interval using an exact count, including a zero-count interval.
law codec_cap_prefix_root_prefix_count_exact:
  for +rows: Nat
  for +hole: Nat
  for +columns: Nat
  for +p: Nat
  for +n: Nat
  for +word: Word(p)
  for +fits: {Nat.is_le(2n+hole, rows) == True{} : Bool}
  for width: {Nat.mul(columns, rows) == Nat.add(p, n) : Nat}
  {Prefix.scan_mass(hole, read_prefix(p, rows, hole, initial_scan(rows, hole, columns), word)) ==
    Codec.count(n, tree(n, Prefix.Cursor{rows, hole,
      read_prefix(p, rows, hole, initial_scan(rows, hole, columns), word)})) : Nat}
