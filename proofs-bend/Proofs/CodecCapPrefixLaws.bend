import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGap.bend as Gap
import ../Tetris/CodecCapPrefix.bend as Prefix
import ./CodecCapGapLaws.bend as GapLaws

# 52. Fixed-bucket board prefix counts

def terminal(cursor: Prefix.Cursor) -> Bool:
  match cursor:
    case Prefix.Cursor{_, _, Prefix.Boundary{Prefix.Suffix{0n, _, _, _}}}: True{}
    case Prefix.Cursor{_, _, Prefix.Dead{}}: True{}
    case _: False{}

# Guarantees: after the last column, or after rejection, the count is exactly the acceptance bit.
# Why it matters: this is the leaf equation for exact prefix counting.
law codec_cap_prefix_terminal_exact:
  for +cursor: Prefix.Cursor
  for done: {terminal(cursor) == True{} : Bool}
  {Prefix.mass(cursor) == Codec.size(Prefix.accept(cursor)) : Nat}

def Partition(+rows: Nat, +hole: Nat, +scan: Prefix.Scan) -> Type:
  {Prefix.scan_mass(hole, scan) ==
    Nat.add(Prefix.scan_mass(hole, Prefix.scan_step(rows, hole, scan, False{})),
      Prefix.scan_mass(hole, Prefix.scan_step(rows, hole, scan, True{}))) : Nat}

# Guarantees: a readable cap stage counts the sum of its zero and one continuations, including closing the cap column.
# Why it matters: the single-column gap formula remains exact in the board cursor.
law codec_cap_prefix_cap_partition:
  for +rows: Nat
  for +hole: Nat
  for +prefix: Gap.FixedCapPrefix
  for +suffix: Prefix.Suffix
  for readable: {GapLaws.readable_cap_prefix(prefix) == True{} : Bool}
  Partition(rows, hole, Prefix.Cap{prefix, suffix})

# Guarantees: a new column splits exactly into the ordinary and the cap branch whenever the fixed hole fits below the top cell.
# Why it matters: an unopened column uses the same count as its first bit split.
law codec_cap_prefix_boundary_partition:
  for +rows: Nat
  for +hole: Nat
  for fits: {Nat.is_le(2n+hole, rows) == True{} : Bool}
  for +columns: Nat
  for +roles: Gap.Roles
  for +odd: Bool
  for +need_empty: Bool
  Partition(rows, hole, Prefix.Boundary{Prefix.Suffix{1n+columns, roles, odd, need_empty}})

# Guarantees: the next bit of an undecided ordinary column either lowers the height bound or fixes the column to a positive height.
# Why it matters: forced empty upper cells and closure of a fully empty column both preserve exact prefix counts.
law codec_cap_prefix_ordinary_partition:
  for +rows: Nat
  for +hole: Nat
  for +remaining: Nat
  for +suffix: Prefix.Suffix
  Partition(rows, hole, Prefix.OpenOrdinary{1n+remaining, suffix})

# Guarantees: an ordinary column with a fixed positive height has only one possible next bit until it closes.
# Why it matters: zero in its filled suffix rejects without changing any other branch weight.
law codec_cap_prefix_filled_partition:
  for +rows: Nat
  for +hole: Nat
  for +remaining: Nat
  for +suffix: Prefix.Suffix
  Partition(rows, hole, Prefix.FilledOrdinary{1n+remaining, suffix})
