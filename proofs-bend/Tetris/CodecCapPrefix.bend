# Top-down, column-major prefixes for one fixed highest-hole bucket.
import Base
import ./CodecCapGap.bend as Gap
import ./CodecArithmetic.bend as Arithmetic
import ./CodecHoleFree.bend as HoleFree

type Suffix is Data:
  Suffix{columns: Nat, roles: Gap.Roles, odd: Bool, need_empty: Bool}

type Scan is Data:
  Boundary{suffix: Suffix}
  OpenOrdinary{remaining: Nat, suffix: Suffix}
  FilledOrdinary{remaining: Nat, suffix: Suffix}
  Cap{prefix: Gap.FixedCapPrefix, suffix: Suffix}
  Dead{}

type Cursor is Data:
  Cursor{rows: Nat, hole: Nat, scan: Scan}

def start_if(rows: Nat, hole: Nat, columns: Nat, fits: Bool) -> Cursor:
  match fits:
    case False{}: Cursor{rows, hole, Dead{}}
    case True{}: Cursor{rows, hole, Boundary{Suffix{columns, Gap.NeedBoth{}, False{}, True{}}}}

def start(+rows: Nat, +hole: Nat, columns: Nat) -> Cursor:
  start_if(rows, hole, columns, Nat.is_le(2n+hole, rows))

def weighted(+hole: Nat, suffix: Suffix) -> Nat:
  Suffix{columns, roles, odd, need_empty} = suffix
  Gap.height_completion_weight(hole, hole, columns, roles, odd, need_empty)

def open_mass(+hole: Nat, +remaining: Nat, suffix: Suffix) -> Nat:
  Suffix{columns, roles, odd, need_empty} = suffix
  Gap.open_column_weight(Nat.min(remaining, hole), hole, hole, columns, roles, odd, need_empty)

def cap_mass(+hole: Nat, prefix: Gap.FixedCapPrefix, suffix: Suffix) -> Nat:
  Suffix{+columns, +roles, +odd, +need_empty} = suffix
  Gap.fixed_y_cap_weight(hole, prefix,
    weighted(hole, Suffix{columns, Gap.solid_column(roles), odd, need_empty}),
    weighted(hole, Suffix{columns, Gap.gap_column(roles), odd, need_empty}))

def scan_mass(+hole: Nat, scan: Scan) -> Nat:
  match scan:
    case Boundary{suffix}: weighted(hole, suffix)
    case OpenOrdinary{remaining, suffix}: open_mass(hole, remaining, suffix)
    case FilledOrdinary{remaining, suffix}: weighted(hole, suffix)
    case Cap{prefix, suffix}: cap_mass(hole, prefix, suffix)
    case Dead{}: 0n

def mass(cursor: Cursor) -> Nat:
  Cursor{rows, hole, scan} = cursor
  scan_mass(hole, scan)

def close_empty(suffix: Suffix) -> Scan:
  Suffix{columns, roles, odd, need_empty} = suffix
  Boundary{Suffix{columns, Gap.empty_column(roles), odd, False{}}}

def filled_or_close(remaining: Nat, suffix: Suffix) -> Scan:
  match remaining:
    case 0n: Boundary{suffix}
    case 1n+n: FilledOrdinary{remaining, suffix}

def fill_ordinary(+remaining: Nat, suffix: Suffix, fits: Bool) -> Scan:
  match suffix fits:
    case _ False{}: Dead{}
    case Suffix{columns, roles, odd, need_empty} True{}:
      filled_or_close(remaining, Suffix{columns, Gap.empty_column(roles),
        HoleFree.flip(odd, Arithmetic.odd_rows(1n+remaining)), need_empty})

def open_or_empty(remaining: Nat, suffix: Suffix) -> Scan:
  match remaining:
    case 0n: close_empty(suffix)
    case 1n+n: OpenOrdinary{remaining, suffix}

def cap_or_close(prefix: Gap.FixedCapPrefix, suffix: Suffix) -> Scan:
  match prefix suffix:
    case Gap.Solid{0n} Suffix{columns, roles, odd, need_empty}:
      Boundary{Suffix{columns, Gap.solid_column(roles), odd, need_empty}}
    case Gap.Gapped{0n, True{}} Suffix{columns, roles, odd, need_empty}:
      Boundary{Suffix{columns, Gap.gap_column(roles), odd, need_empty}}
    case Gap.Gapped{0n, False{}} _: Dead{}
    case Gap.CapDead{} _: Dead{}
    case p s: Cap{p, s}

def scan_step(+rows: Nat, +hole: Nat, scan: Scan, filled: Bool) -> Scan:
  match scan filled:
    case Boundary{Suffix{0n, _, _, _}} _: Dead{}
    case Boundary{Suffix{1n+cols, roles, odd, need_empty}} False{}:
      open_or_empty(Nat.sub(rows, 1n), Suffix{cols, roles, odd, need_empty})
    case Boundary{Suffix{1n+cols, roles, odd, need_empty}} True{}:
      Cap{Gap.Above{Nat.sub(rows, 2n+hole)}, Suffix{cols, roles, odd, need_empty}}
    case OpenOrdinary{1n+r, suffix} False{}: open_or_empty(r, suffix)
    case OpenOrdinary{1n++r, suffix} True{}: fill_ordinary(r, suffix, Nat.is_le(1n+r, hole))
    case FilledOrdinary{1n+r, suffix} True{}: filled_or_close(r, suffix)
    case Cap{prefix, suffix} bit: cap_or_close(Gap.fixed_y_cap_step(hole, prefix, bit), suffix)
    case _ _: Dead{}

def step(cursor: Cursor, filled: Bool) -> Cursor:
  Cursor{+rows, +hole, scan} = cursor
  Cursor{rows, hole, scan_step(rows, hole, scan, filled)}

def accept(cursor: Cursor) -> Bool:
  match cursor:
    case Cursor{_, _, Boundary{Suffix{0n, Gap.Complete{}, False{}, False{}}}}: True{}
    case _: False{}

# Swap the lower-hole obligation between the two caps by reversing the
# role bit at the highest-hole row. The unchanged cursor still consumes
# every other bit directly.
def split_flip(scan: Scan) -> Bool:
  match scan:
    case Cap{Gap.Above{0n}, _}: True{}
    case _: False{}

def split_bit(flip: Bool, bit: Bool) -> Bool:
  match flip:
    case False{}: bit
    case True{}: Bool.not(bit)

def split_step(cursor: Cursor, bit: Bool) -> Cursor:
  Cursor{+rows, +hole, +scan} = cursor
  Cursor{rows, hole, scan_step(rows, hole, scan, split_bit(split_flip(scan), bit))}
