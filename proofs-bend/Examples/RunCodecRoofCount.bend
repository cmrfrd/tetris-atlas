import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofProfile.bend as Roof

def same_profile(left: Roof.Profile, right: Roof.Profile) -> Bool:
  Roof.Profile{height, run} = left
  Roof.Profile{other_height, other_run} = right
  Bool.and(Nat.is_eq(height, other_height), Nat.is_eq(run, other_run))

def allowed(+column: U32, lane: Count.Lane) -> Bool:
  Count.Lane{profile, +must_fill, must_empty} = lane
  Bool.and(same_profile(Roof.read(column), profile),
    Bool.and(U32.is_eq(U32.and(column, must_fill), must_fill), U32.is_zero(U32.and(column, must_empty))))

def matches(columns: +List<U32>, lanes: +List<Count.Lane>) -> Bool:
  match columns lanes:
    case Nil{} Nil{}: True{}
    case Con{column, tail} Con{lane, rest}: Bool.and(allowed(column, lane), matches(tail, rest))
    case _ _: False{}

def small_columns(+word: U32) -> +List<U32>:
  [U32.and(word, 15), U32.and(U32.shrn(word, 4n), 15),
    U32.and(U32.shrn(word, 8n), 15), U32.and(U32.shrn(word, 12n), 15)]

def add_if(flag: Bool, total: Nat) -> Nat:
  match flag:
    case False{}: total
    case True{}: 1n+total

def sample(+word: U32, holes: Nat, lanes: +List<Count.Lane>) -> Bool:
  +columns = small_columns(word)
  Bool.and(matches(columns, lanes), Catalog.accepts_stats(4n, holes, Catalog.measure(columns)))

def visit(index: Nat, +holes: Nat, +lanes: +List<Count.Lane>) -> Nat:
  match index:
    case 0n: add_if(sample(0, holes, lanes), 0n)
    case 1n++k:
      add_if(sample(U32.from_nat(1n+k), holes, lanes), visit(k, holes, lanes))

def expect(+name: String, +observed: String, +expected: String, same: Bool) -> IO(Unit):
  match same:
    case False{}: IO.die(Unit, 1, String.concat([name, " observed=", observed, " expected=", expected]))
    case True{}: IO.print(String.concat([name, "=", observed]))

def check(name: String, +observed: String, +expected: String) -> IO(Unit):
  expect(name, observed, expected, String.eq(observed, expected))

def full_fixture(ones: U32, zeros: U32) -> +List<Count.Lane>:
  +top : Count.Lane = Count.Lane{Roof.Profile{20n, 5n}, 0, 0}
  +low : Count.Lane = Count.Lane{Roof.Profile{15n, 5n}, 0, 0}
  [Count.Lane{Roof.Profile{20n, 5n}, ones, zeros}, low, top, low, top, low, top, low, top, low]

def small_fixture(+paid: U32, +empty: U32) -> +List<Count.Lane>:
  [Count.Lane{Roof.Profile{4n, 1n}, paid, empty}, Count.Lane{Roof.Profile{4n, 3n}, 0, 0},
    Count.Lane{Roof.Profile{3n, 1n}, 0, 0}, Count.Lane{Roof.Profile{3n, 2n}, 0, 0}]

def compare_small(name: String, +holes: Nat, +lanes: +List<Count.Lane>) -> IO(Unit):
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{4n, 20n}, 4n, holes}
  check(name, Digits.show(Count.count(key, lanes)), Nat.show(visit(65535n, holes, lanes)))

def main() -> IO(Unit):
  do IO<Unit>:
    compare_small("small_no_prefix", 6n, small_fixture(0, 0))
    compare_small("small_known_one", 6n, small_fixture(1, 0))
    compare_small("small_known_zero", 6n, small_fixture(0, 1))
    compare_small("small_tight_holes", 5n, small_fixture(0, 0))
    compare_small("small_clash", 6n, small_fixture(4, 0))
    check("empty", Digits.show(Count.count(Catalog.CodecKey{Catalog.Dimensions{1n, 20n}, 2n, 0n},
      [Count.Lane{Roof.Profile{0n, 0n}, 0, 0}])), "1")
    # Ten fully free rows, five rows with five forced cells, five fixed rows.
    # The even-cell mass is (1022^10 * 31^5 + 1024) / 2.
    check("wide", Digits.show(Count.count(Catalog.CodecKey{Catalog.Dimensions{10n, 20n}, 20n, 200n}, full_fixture(0, 0))),
      "17794567279877322299131873025842561024")

    check("wide_prefix_zero", Digits.show(Count.count(Catalog.CodecKey{Catalog.Dimensions{10n, 20n}, 20n, 200n}, full_fixture(0, 1))),
      "8897283639938661149565936512921280512")
    check("wide_prefix_one", Digits.show(Count.count(Catalog.CodecKey{Catalog.Dimensions{10n, 20n}, 20n, 200n}, full_fixture(1, 0))),
      "8897283639938661149565936512921280512")
