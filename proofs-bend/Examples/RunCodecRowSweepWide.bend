import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecMemo.bend as Memo
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweepWide.bend as Wide
import ../Tetris/CodecWide.bend as ZeroHole
import ../Tetris/CodecWideCount.bend as Legacy
import ./CodecArithmetic.bend as Compare
import ./CodecMass.bend as Fixtures
import ./RunCodecMemo.bend as Probe

def same(a: Digits.Number, b: Digits.Number) -> Bool:
  Cmp.is_eq(Digits.cmp(a, b))

def matches(id: Digits.Number, actual: Maybe<&2, Digits.Number>) -> Bool:
  match actual:
    case None{}: False{}
    case Some{saved}: same(id, saved)

def rejected(-n: Nat, result: Maybe<&2, Word(n)>) -> Bool:
  match result:
    case None{}: True{}
    case Some{board}: False{}

def rank_selected(+key: Catalog.Key, plan: Wide.Codec<key>, id: Digits.Number, result: Maybe<&2, Catalog.Board(key)>) -> Bool:
  match result:
    case None{}: False{}
    case Some{word}: matches(id, Wide.encode(key, plan, word))

def round_trip(+key: Catalog.Key, +plan: Wide.Codec<key>, +id: Digits.Number) -> Bool:
  rank_selected(key, plan, id, Wide.decode(key, plan, id))

def compare_ids(left: Nat, +key: Catalog.Key, +plan: Wide.Codec<key>, +table: Board.Table<Catalog.width(key)>,
  +id: Nat, +size: Nat) -> Bool:
  match left:
    case 0n: True{}
    case 1n+k:
      +wide_id = Digits.from_nat(id)
      Bool.and(round_trip(key, plan, wide_id),
        Bool.and(Compare.same_word(Catalog.width(key), Wide.decode(key, plan, wide_id), Board.select(Catalog.width(key), table, id)),
          compare_ids(k, key, plan, table, Nat.mod(Nat.add(id, 2147483647n), size), size)))

def report(ok: Bool, size: Digits.Number) -> IO(Unit):
  match ok:
    case False{}:
      do IO<Unit>:
        IO.print_err("wide row-sweep codec probe failed")
        IO.exit(1)
    case True{}: IO.print(String.append("structural codec count = ", Digits.show(size)))

def compare(+key: Catalog.Key, source: Maybe<&2, Wide.Codec<key>>) -> IO(Unit):
  match source:
    case None{}: report(False{}, Digits.NumberZero{})
    case Some{+plan}:
      +table = Memo.build(key)
      +size = Board.count(Catalog.width(key), table)
      +actual = Wide.capacity(key, plan)
      report(Bool.and(same(Digits.from_nat(size), actual),
        Bool.and(compare_ids(128n, key, plan, table, 0n, size),
          rejected(Catalog.width(key), Wide.decode(key, plan, actual)))), actual)

def power_of_two(bits: Nat, value: Digits.Number) -> Digits.Number:
  match bits:
    case 0n: value
    case 1n+k: power_of_two(k, Digits.scale(2n, value))

def boundaries(+key: Catalog.Key, +plan: Wide.Codec<key>, +actual: Digits.Number, +middle: Digits.Number) -> Bool:
  +n = Catalog.width(key)
  +one = Digits.from_nat(1n)
  +last = Digits.subtract(actual, one, 0n)
  Bool.and(Digits.canonical(actual), Bool.and(Digits.lt(middle, actual),
    Bool.and(round_trip(key, plan, Digits.NumberZero{}),
      Bool.and(round_trip(key, plan, middle),
        Bool.and(round_trip(key, plan, last),
          Bool.and(rejected(n, Wide.decode(key, plan, actual)),
            rejected(n, Wide.decode(key, plan, Digits.NumberDigit{0n, Digits.NumberZero{}}))))))))

def expect_large(+key: Catalog.Key, result: Maybe<&2, Wide.Codec<key>>, expected: String, power: Nat) -> IO(Unit):
  match result:
    case None{}: report(False{}, Digits.NumberZero{})
    case Some{+plan}:
      +actual = Wide.capacity(key, plan)
      report(Bool.and(String.eq(Digits.show(actual), expected),
        boundaries(key, plan, actual, power_of_two(power, Digits.from_nat(1n)))), actual)

# For each positive height, all rows below its top are nonempty and nonfull.
# Width 14 has 8190 even row masks and 8192 odd masks after those exclusions.
# Sum the even counts over heights 0 through 28.
def catalog_fixture() -> IO(Unit):
  +key = {Catalog.CodecKey{Catalog.Dimensions{14n, 28n}, 28n, 392n} : Catalog.Key}
  expect_large(key, Wide.compile(key),
    "5026553627308918991946554375069881839897967151521136814384321024096066367321041337277964299352899104937239898978634411", 335n)

# Width 12 has [990, 1024, 1056, 1024] allowed masks by residue.
def catalog_four() -> IO(Unit):
  +key = {Catalog.CodecKey{Catalog.Dimensions{12n, 28n}, 28n, 336n} : Catalog.Key}
  expect_large(key, Wide.compile(key),
    "34529125193224107217992259998515800150109170796721807914196762307216941003660054016279628318278442891", 300n)

def zero_hole_fixture() -> IO(Unit):
  +key = {Catalog.CodecKey{Catalog.Dimensions{14n, 28n}, 28n, 0n} : Catalog.Key}
  expect_large(key, Wide.compile(key), "57749556422928464669", 48n)

def regular(+key: Catalog.Key, result: Maybe<&2, Wide.Codec<key>>) -> IO(Unit):
  match result:
    case None{}: report(False{}, Digits.NumberZero{})
    case Some{+plan}:
      +actual = Wide.capacity(key, plan)
      report(boundaries(key, plan, actual, power_of_two(48n, Digits.from_nat(1n))), actual)

def standard_fixture() -> IO(Unit):
  +key = Fixtures.key(10n, 20n, 2n)
  regular(key, Wide.compile(key))

def scale_reference(+value: Digits.Number, parts: Nat & Nat) -> Digits.Number:
  (high, low) = parts
  Digits.add(Digits.scale(low, value), Digits.scale(1024n, Digits.scale(high, value)))

def weight_matches(+factor: Nat, +value: Digits.Number) -> Bool:
  same(scale_reference(value, Nat.divmod(factor, 1024n)), Digits.scale_weight(factor, value))

def weight_grid(factor: Nat, +value: Digits.Number) -> Bool:
  match factor:
    case 0n: weight_matches(0n, value)
    case 1n++k: Bool.and(weight_matches(1n+k, value), weight_grid(k, value))

def report_weights(ok: Bool) -> IO(Unit):
  match ok:
    case False{}: report(False{}, Digits.NumberZero{})
    case True{}: IO.print("32770 native wide weight products match")

def weight_fixture() -> IO(Unit):
  +limit = Nat.sub(Digits.radix(), 1n)
  +maximal = {Digits.NumberDigit{limit, Digits.NumberDigit{limit, Digits.NumberDigit{limit, Digits.NumberZero{}}}} : Digits.Number}
  +alternating = {Digits.NumberDigit{limit, Digits.NumberDigit{0n, Digits.NumberDigit{limit, Digits.NumberZero{}}}} : Digits.Number}
  report_weights(Bool.and(weight_grid(16384n, maximal), weight_grid(16384n, alternating)))

# After 19 leading zeros in the first column only its bottom cell remains.
# The nine untouched columns can spend at most 171 holes. Each nonempty
# row above the bottom has 255 even and 256 odd masks. The bottom has
# 510 even and 512 odd masks after excluding the empty and full masks.
def pending_fixture() -> IO(Unit):
  +key = Fixtures.key(10n, 20n, 171n)
  +actual = Wide.count(Residual.rules(key), 181n, Residual.initial(key))
  report(String.eq(Digits.show(actual), "1476619933109410664201668947637474490803978636220165121"), actual)

def old_count(count: Legacy.Count) -> Digits.Number:
  Legacy.Count{high, low} = count
  Digits.add(power_of_two(40n, Digits.from_nat(high)), Digits.from_nat(low))

def grid_count(+key: Catalog.Key, simple: Maybe<&2, ZeroHole.Compiled<key>>, swept: Maybe<&2, Wide.Codec<key>>) -> Bool:
  match simple swept:
    case Some{expected} Some{actual}:
      same(old_count(ZeroHole.capacity(key, expected)), Wide.capacity(key, actual))
    case _ _: False{}

def grid_key(columns: Nat, rows: Nat) -> Bool:
  +key = {Catalog.CodecKey{Catalog.Dimensions{columns, 28n}, rows, 0n} : Catalog.Key}
  grid_count(key, ZeroHole.compile(key), Wide.compile(key))

def grid_rows(rows: Nat, +columns: Nat) -> Bool:
  match rows:
    case 0n: True{}
    case 1n++k: Bool.and(grid_key(columns, 2n+k), grid_rows(k, columns))

def grid_columns(columns: Nat) -> Bool:
  match columns:
    case 0n: True{}
    case 1n++k: Bool.and(grid_rows(27n, 1n+k), grid_columns(k))

def grid_report(ok: Bool) -> IO(Unit):
  match ok:
    case False{}: report(False{}, Digits.NumberZero{})
    case True{}: IO.print("378 zero-hole capacities match")

def measure_ids(left: Nat, +key: Catalog.Key, +plan: Wide.Codec<key>, +id: Nat, +size: Nat) -> Bool:
  match left:
    case 0n: True{}
    case 1n+k:
      Bool.and(round_trip(key, plan, Digits.from_nat(id)),
        measure_ids(k, key, plan, Nat.mod(Nat.add(id, 2147483647n), size), size))

def measure(+key: Catalog.Key, source: Maybe<&2, Wide.Codec<key>>) -> IO(Unit):
  match source:
    case None{}: report(False{}, Digits.NumberZero{})
    case Some{+plan}:
      +size = {396487310n : Nat}
      +actual = Wide.capacity(key, plan)
      report(Bool.and(same(Digits.from_nat(size), actual), measure_ids(512n, key, plan, 0n, size)), actual)

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe, Con{"catalog", more}}: catalog_fixture()
    case Con{exe, Con{"four", more}}: catalog_four()
    case Con{exe, Con{"zero", more}}: zero_hole_fixture()
    case Con{exe, Con{"standard", more}}: standard_fixture()
    case Con{exe, Con{"weights", more}}: weight_fixture()
    case Con{exe, Con{"pending", more}}: pending_fixture()
    case Con{exe, Con{"grid", more}}: grid_report(grid_columns(14n))
    case Con{exe, Con{"queries", more}}:
      +key = Probe.fixture(2n)
      measure(key, Wide.compile(key))
    case _:
      +key = Probe.fixture(2n)
      compare(key, Wide.compile(key))

def main() -> IO(Unit):
  IO.bind(List<String>, Unit, IO.args(), args => dispatch(args))
