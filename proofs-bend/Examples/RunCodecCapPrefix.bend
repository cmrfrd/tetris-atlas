import Base
import ../Tetris/CodecArithmetic.bend as Arithmetic
import ../Tetris/CodecCapGap.bend as Gap
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweepWide.bend as Wide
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

def matches_split_role(+rows: Nat, +hole: Nat, +high: U32, +low: U32) -> Bool:
  +above = U32.shrn(high, 1n+hole)
  +at_lower_cap = U32.shrn(low, hole)
  +expected = Nat.sub(rows, 1n)
  Bool.and(U32.is_eq(above, row_mask(Nat.sub(rows, 1n+hole))),
    Bool.and(Bool.not(C.cell(high, hole)), Bool.and(U32.is_eq(at_lower_cap, row_mask(Nat.sub(rows, hole))),
      Bool.and(Nat.is_eq(C.column_count(high), expected), Nat.is_eq(C.column_count(low), expected)))))

def cap_pair(split: Bool, +rows: Nat, +hole: Nat, +left: U32, +right: U32) -> Bool:
  match split:
    case False{}:
      +mask = row_mask(rows)
      Bool.or(Bool.and(U32.is_eq(left, mask), matches_gap(rows, hole, right)),
        Bool.and(U32.is_eq(right, mask), matches_gap(rows, hole, left)))
    case True{}:
      Bool.or(matches_split_role(rows, hole, left, right), matches_split_role(rows, hole, right, left))

def matches_pair(+split: Bool, +rows: Nat, +hole: Nat, +left: U32, +right: U32, a: U32, b: U32) -> Bool:
  Bool.and(matches_ordinary(hole, a, b), cap_pair(split, rows, hole, left, right))

def belongs(+split: Bool, +rows: Nat, +hole: Nat, +word: U32) -> Bool:
  +mask = row_mask(rows)
  +a = U32.and(U32.shrn(word, Nat.mul(3n, rows)), mask)
  +b = U32.and(U32.shrn(word, Nat.double(rows)), mask)
  +c = U32.and(U32.shrn(word, rows), mask)
  +d = U32.and(word, mask)
  Bool.or(matches_pair(split, rows, hole, a, c, b, d),
    Bool.or(matches_pair(split, rows, hole, a, d, b, c), matches_pair(split, rows, hole, b, d, a, c)))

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

def exhaustive(~step: Prefix.Cursor -> Bool -> Prefix.Cursor, +split: Bool, +remaining: Nat, +rows: Nat, +hole: Nat, +cursor: Prefix.Cursor, +word: U32) -> Receipt:
  match remaining:
    case 0n: leaf(cursor, belongs(split, rows, hole, word))
    case 1n+n:
      +left = U32.shl(word)
      combine(cursor,
        exhaustive(~step, split, n, rows, hole, step(cursor, False{}), left),
        exhaustive(~step, split, n, rows, hole, step(cursor, True{}), U32.or(left, 1)))

def print_result(form: String, hole: Nat, receipt: Receipt) -> IO(Unit):
  match receipt:
    case Receipt{count, True{}}:
      IO.print(String.concat([form, " exact at every reduced-board prefix, hole ", Nat.show(hole), " layouts ", Nat.show(count)]))
    case Receipt{count, False{}}: IO.die(Unit, 1, "Prefix cursor disagreed with explicit mask enumeration")

def leaf_matches(+cursor: Prefix.Cursor, +expected: Bool) -> Bool:
  Bool.and(Nat.is_eq(Prefix.mass(cursor), Bool.pick(Nat, expected, 1n, 0n)),
    Bool.pick(Bool, expected, Prefix.accept(cursor), Bool.not(Prefix.accept(cursor))))

def full_path(~step: Prefix.Cursor -> Bool -> Prefix.Cursor, +fuel: Nat, +remaining: Nat, +column: U32, +rest: +List<U32>,
  +cursor: Prefix.Cursor, +expected: Bool) -> Bool:
  match fuel remaining rest:
    case _ 0n Nil{}: leaf_matches(cursor, expected)
    case 0n _ _: False{}
    case 1n+f 0n Con{head, tail}:
      full_path(~step, f, 20n, head, tail, cursor, expected)
    case 1n+f 1n+n cols:
      +zero = step(cursor, False{})
      +one = step(cursor, True{})
      Bool.and(Nat.is_eq(Prefix.mass(cursor), Nat.add(Prefix.mass(zero), Prefix.mass(one))),
        full_path(~step, f, n, column, cols, Bool.pick(Prefix.Cursor, C.cell(column, n), one, zero), expected))

def full_checks() -> Bool:
  +upper16 = C.columns(G.Board{0, 0, 0, 0, 3, 3, 0, 983038, 0, 1048575})
  +upper17 = C.columns(G.Board{1048575, 0, 917502, 0, 3, 3, 0, 0, 0, 0})
  +upper18 = C.columns(Fixture.full_target_o_lift())
  +a = Prefix.start(20n, 16n, 10n)
  +b = Prefix.start(20n, 17n, 10n)
  +c = Prefix.start(20n, 18n, 10n)
  Bool.and(full_path(~(cursor => bit => Prefix.step(cursor, bit)), 210n, 0n, 0, upper16, a, True{}),
    Bool.and(full_path(~(cursor => bit => Prefix.step(cursor, bit)), 210n, 0n, 0, upper17, b, True{}),
      Bool.and(full_path(~(cursor => bit => Prefix.step(cursor, bit)), 210n, 0n, 0, upper18, c, True{}),
        Bool.and(full_path(~(cursor => bit => Prefix.step(cursor, bit)), 210n, 0n, 0, upper18, a, False{}),
          full_path(~(cursor => bit => Prefix.step(cursor, bit)), 210n, 0n, 0, upper16, b, False{})))))

def report_full(ok: Bool) -> IO(Unit):
  match ok:
    case True{}: IO.print("10x20 controls preserve every prefix split and the selected highest hole")
    case False{}: IO.die(Unit, 1, "Full-height prefix control disagreed")

def split_full_checks() -> Bool:
  +left = C.columns(Fixture.split_left_gap())
  +right = C.columns(Fixture.split_right_gap())
  +normal = C.columns(Fixture.full_target_o_lift())
  +a = Prefix.start(20n, 16n, 10n)
  +c = Prefix.start(20n, 18n, 10n)
  Bool.and(full_path(~(cursor => bit => Prefix.split_step(cursor, bit)), 210n, 0n, 0, left, a, True{}),
    Bool.and(full_path(~(cursor => bit => Prefix.split_step(cursor, bit)), 210n, 0n, 0, right, c, True{}),
      Bool.and(full_path(~(cursor => bit => Prefix.split_step(cursor, bit)), 210n, 0n, 0, normal, c, False{}),
        full_path(~(cursor => bit => Prefix.step(cursor, bit)), 210n, 0n, 0, right, c, False{}))))

# The caps contribute 39 cells. At height h, the column with one
# lower hole contributes h-1, so the other seven heights match h's
# parity. The empty column must be among those seven.
def defect_height_sum(+heights: Nat, +bound: Nat) -> Nat:
  match heights:
    case 0n: 0n
    case 1n+k:
      +rest = Gap.height_word_count(bound, 7n, Arithmetic.odd_rows(2n+k), True{})
      Nat.add(Nat.mul(1n+k, rest), defect_height_sum(k, bound))

def defect_bucket(+bound: Nat) -> Nat:
  Nat.mul(Nat.mul(Gap.placements(10n), 8n), defect_height_sum(Nat.sub(bound, 1n), bound))

def report_defect(+raw: Digits.Number, two_families: Nat) -> IO(Unit):
  +extra = Nat.add(defect_bucket(16n), Nat.add(defect_bucket(17n), defect_bucket(18n)))
  +combined = Nat.add(two_families, extra)
  IO.print(String.concat(["ordinary_defect_candidate=", Nat.show(extra), " projected_three_family_removed=",
    Nat.show(combined), " projected_three_family_retained=", Digits.show(Filter.subtract_count(raw, combined))]))

def report_projection(plan: Maybe<&2, Wide.Codec<Fixture.full_key()>>) -> IO(Unit):
  match plan:
    case None{}: IO.die(Unit, 1, "Could not compile the structural key")
    case Some{codec}:
      +raw = Wide.capacity(Fixture.full_key(), codec)
      +per_family = Filter.family_mass(Filter.family_start())
      +combined = Nat.double(per_family)
      +projected = Filter.subtract_count(raw, combined)
      do IO<Unit>:
        IO.print(String.concat(["raw=", Digits.show(raw), " per_family=", Nat.show(per_family), " projected_removed=",
          Nat.show(combined), " projected_retained=", Digits.show(projected)]))
        report_defect(raw, combined)

def main() -> IO(Unit):
  do IO<Unit>:
    print_result("original", 1n, exhaustive(~(cursor => bit => Prefix.step(cursor, bit)), False{}, 16n, 4n, 1n, Prefix.start(4n, 1n, 4n), 0))
    print_result("original", 2n, exhaustive(~(cursor => bit => Prefix.step(cursor, bit)), False{}, 16n, 4n, 2n, Prefix.start(4n, 2n, 4n), 0))
    print_result("split", 1n, exhaustive(~(cursor => bit => Prefix.split_step(cursor, bit)), True{}, 16n, 4n, 1n, Prefix.start(4n, 1n, 4n), 0))
    print_result("split", 2n, exhaustive(~(cursor => bit => Prefix.split_step(cursor, bit)), True{}, 16n, 4n, 2n, Prefix.start(4n, 2n, 4n), 0))
    report_full(Bool.and(full_checks(), split_full_checks()))
    report_projection(Wide.compile(Fixture.full_key()))
