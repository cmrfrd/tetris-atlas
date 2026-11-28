# Column-state compiler for the even-cell, zero-hole carrier. A layer shares
# all four suffix states, and a forced column shares its rejecting branches.
import Base
import ./BoardCodec.bend as C
import ./CodecPrefix.bend as P

type Layer<-n: Nat> is Data:
  Layer{dead: C.Table<n>, even: C.Table<n>, odd: C.Table<n>,
    even_need_empty: C.Table<n>, odd_need_empty: C.Table<n>}

def rejected(-n: Nat, layer: Layer<n>) -> C.Table<n>:
  Layer{dead, even, odd, even_need_empty, odd_need_empty} = layer
  dead

def choose(+n: Nat, layer: Layer<n>, odd: Bool, need_empty: Bool) -> C.Table<n>:
  match layer odd need_empty:
    case Layer{dead, even, other, need_even, need_odd} False{} False{}: even
    case Layer{dead, even, other, need_even, need_odd} True{} False{}: other
    case Layer{dead, even, other, need_even, need_odd} False{} True{}: need_even
    case Layer{dead, even, other, need_even, need_odd} True{} True{}: need_odd

def terminal() -> Layer<0n>:
  +dead = C.leaf(False{})
  Layer{dead, C.leaf(True{}), dead, dead, dead}

type Forced<-n: Nat> is Data:
  Forced{good: C.Table<n>, dead: C.Table<n>}

def add_one(+n: Nat, pair: Forced<n>) -> Forced<1n+n>:
  Forced{good, +dead} = pair
  Forced{C.fork(n, dead, good), C.fork(n, dead, dead)}

def force_ones(+rows: Nat, +n: Nat, good: C.Table<n>, dead: C.Table<n>) -> Forced<Nat.add(rows, n)>:
  match rows:
    case 0n: Forced{good, dead}
    case 1n+r: add_one(Nat.add(r, n), force_ones(r, n, good, dead))

def forced(-n: Nat, pair: Forced<n>) -> C.Table<n>:
  Forced{good, dead} = pair
  good

def parity(rows: Nat) -> Bool:
  match rows:
    case 0n: False{}
    case 1n+r: Bool.not(parity(r))

def flip(odd: Bool, toggle: Bool) -> Bool:
  match toggle:
    case False{}: odd
    case True{}: Bool.not(odd)

# Before the first one, zero leaves the height undecided. The first one
# fixes the column's height to the remaining row count and forces all its
# lower bits to one. The zero-height alternative satisfies need_empty.
def column(+rows: Nat, +n: Nat, +suffix: Layer<n>, +odd: Bool, +need_empty: Bool, +odd_height: Bool) ->
  C.Table<Nat.add(rows, n)>:
  match rows:
    case 0n: choose(n, suffix, odd, False{})
    case 1n+r:
      +remaining = Nat.add(r, n)
      C.fork(remaining, column(r, n, suffix, odd, need_empty, Bool.not(odd_height)),
        forced(remaining, force_ones(r, n, choose(n, suffix, flip(odd, odd_height), need_empty), rejected(n, suffix))))

def add_column(+rows: Nat, +n: Nat, +suffix: Layer<n>) -> Layer<Nat.add(rows, n)>:
  +odd_height = parity(rows)
  Layer{P.repeat(rows, n, rejected(n, suffix)),
    column(rows, n, suffix, False{}, False{}, odd_height),
    column(rows, n, suffix, True{}, False{}, odd_height),
    column(rows, n, suffix, False{}, True{}, odd_height),
    column(rows, n, suffix, True{}, True{}, odd_height)}

def layers(+columns: Nat, +rows: Nat) -> Layer<Nat.mul(columns, rows)>:
  match columns:
    case 0n: terminal()
    case 1n+c: add_column(rows, Nat.mul(c, rows), layers(c, rows))

def build(+columns: Nat, +rows: Nat) -> C.Table<Nat.mul(columns, rows)>:
  +bits = Nat.mul(columns, rows)
  choose(bits, layers(columns, rows), False{}, True{})
