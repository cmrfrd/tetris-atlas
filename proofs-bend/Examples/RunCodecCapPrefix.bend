import Base
import ../Tetris/Cells.bend as C
import ../Tetris/CodecCapPrefix.bend as Prefix
import ../Tetris/Game.bend as G
import ../Tetris/Solid.bend as Solid
import ./CodecReachability.bend as Fixture

# This oracle reads complete masks and tests all three separated position pairs.
# It does not use cursor roles, parity state or any suffix-count formula.
def row_mask(rows: Nat) -> U32:
  U32.sub(U32.shln(1, rows), 1)

def matches_gap(+rows: Nat, +hole: Nat, +column: U32) -> Bool:
  +top = U32.shrn(column, 1n+hole)
  Bool.and(U32.is_eq(top, row_mask(Nat.sub(rows, 1n+hole))),
    Bool.and(Bool.not(C.cell(column, hole)),
      Nat.is_eq(C.column_count(column), Nat.sub(rows, 2n))))

def matches_ordinary(+hole: Nat, +left: U32, +right: U32) -> Bool:
  +left_height = G.height(left)
  +right_height = G.height(right)
  Bool.and(Bool.and(Solid.column(left), Solid.column(right)),
    Bool.and(Bool.or(U32.is_zero(left), U32.is_zero(right)),
      Bool.and(Bool.and(Nat.is_le(left_height, hole), Nat.is_le(right_height, hole)),
        Nat.is_eq(Nat.mod(Nat.add(left_height, right_height), 2n), 0n))))

def matches_pair(+rows: Nat, +hole: Nat, +left: U32, +right: U32, a: U32, b: U32) -> Bool:
  +mask = row_mask(rows)
  Bool.and(matches_ordinary(hole, a, b),
    Bool.or(Bool.and(U32.is_eq(left, mask), matches_gap(rows, hole, right)),
      Bool.and(U32.is_eq(right, mask), matches_gap(rows, hole, left))))

def belongs(+rows: Nat, +hole: Nat, +word: U32) -> Bool:
  +mask = row_mask(rows)
  +a = U32.and(U32.shrn(word, Nat.mul(3n, rows)), mask)
  +b = U32.and(U32.shrn(word, Nat.double(rows)), mask)
  +c = U32.and(U32.shrn(word, rows), mask)
  +d = U32.and(word, mask)
  Bool.or(matches_pair(rows, hole, a, c, b, d),
    Bool.or(matches_pair(rows, hole, a, d, b, c), matches_pair(rows, hole, b, d, a, c)))

type Receipt is Data:
  Receipt{count: Nat, exact: Bool}

def leaf(+cursor: Prefix.Cursor, +belongs: Bool) -> Receipt:
  +expected = Bool.pick(Nat, belongs, 1n, 0n)
  Receipt{expected, Bool.and(Nat.is_eq(Prefix.mass(cursor), expected),
    Bool.pick(Bool, belongs, Prefix.accept(cursor), Bool.not(Prefix.accept(cursor))))}

def combine(cursor: Prefix.Cursor, zero: Receipt, one: Receipt) -> Receipt:
  Receipt{a, a_ok} = zero
  Receipt{b, b_ok} = one
  +total = Nat.add(a, b)
  Receipt{total, Bool.and(Nat.is_eq(Prefix.mass(cursor), total), Bool.and(a_ok, b_ok))}

def exhaustive(+remaining: Nat, +rows: Nat, +hole: Nat, +cursor: Prefix.Cursor, +word: U32) -> Receipt:
  match remaining:
    case 0n: leaf(cursor, belongs(rows, hole, word))
    case 1n+n:
      +left = U32.shl(word)
      combine(cursor,
        exhaustive(n, rows, hole, Prefix.step(cursor, False{}), left),
        exhaustive(n, rows, hole, Prefix.step(cursor, True{}), U32.or(left, 1)))

def print_result(hole: Nat, receipt: Receipt) -> IO(Unit):
  match receipt:
    case Receipt{count, True{}}:
      IO.print(String.concat(["exact at every reduced-board prefix, hole ", Nat.show(hole), " layouts ", Nat.show(count)]))
    case Receipt{count, False{}}: IO.die(Unit, 1, "Prefix cursor disagreed with explicit mask enumeration")

def leaf_matches(+cursor: Prefix.Cursor, +expected: Bool) -> Bool:
  Bool.and(Nat.is_eq(Prefix.mass(cursor), Bool.pick(Nat, expected, 1n, 0n)),
    Bool.pick(Bool, expected, Prefix.accept(cursor), Bool.not(Prefix.accept(cursor))))

def full_path(+fuel: Nat, +remaining: Nat, +column: U32, +rest: +List<U32>,
  +cursor: Prefix.Cursor, +expected: Bool) -> Bool:
  match fuel remaining rest:
    case _ 0n Nil{}: leaf_matches(cursor, expected)
    case 0n _ _: False{}
    case 1n+f 0n Con{head, tail}:
      full_path(f, 20n, head, tail, cursor, expected)
    case 1n+f 1n+n cols:
      +zero = Prefix.step(cursor, False{})
      +one = Prefix.step(cursor, True{})
      Bool.and(Nat.is_eq(Prefix.mass(cursor), Nat.add(Prefix.mass(zero), Prefix.mass(one))),
        full_path(f, n, column, cols, Bool.pick(Prefix.Cursor, C.cell(column, n), one, zero), expected))

def full_checks() -> Bool:
  +upper16 = C.columns(G.Board{0, 0, 0, 0, 3, 3, 0, 983038, 0, 1048575})
  +upper17 = C.columns(G.Board{1048575, 0, 917502, 0, 3, 3, 0, 0, 0, 0})
  +upper18 = C.columns(Fixture.full_target_o_lift())
  +a = Prefix.start(20n, 16n, 10n)
  +b = Prefix.start(20n, 17n, 10n)
  +c = Prefix.start(20n, 18n, 10n)
  Bool.and(full_path(210n, 0n, 0, upper16, a, True{}),
    Bool.and(full_path(210n, 0n, 0, upper17, b, True{}),
      Bool.and(full_path(210n, 0n, 0, upper18, c, True{}),
        Bool.and(full_path(210n, 0n, 0, upper18, a, False{}),
          full_path(210n, 0n, 0, upper16, b, False{})))))

def report_full(ok: Bool) -> IO(Unit):
  match ok:
    case True{}: IO.print("10x20 controls preserve every prefix split and the selected highest hole")
    case False{}: IO.die(Unit, 1, "Full-height prefix control disagreed")

def main() -> IO(Unit):
  do IO<Unit>:
    print_result(1n, exhaustive(16n, 4n, 1n, Prefix.start(4n, 1n, 4n), 0))
    print_result(2n, exhaustive(16n, 4n, 2n, Prefix.start(4n, 2n, 4n), 0))
    report_full(full_checks())
