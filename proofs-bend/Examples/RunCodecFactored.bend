import Base
import ../Tetris/BoardCodec.bend as B
import ../Tetris/CodecCatalog.bend as C
import ../Tetris/CodecFactored.bend as F
import ../Tetris/CodecFactors.bend as P
import ../Tetris/CodecMemo.bend as M
import ../Tetris/CodecMass.bend as Reference
import ../Tetris/CodecResidual.bend as R
import ./CodecArithmetic.bend as Compare
import ./CodecMass.bend as Fixtures
import ./RunCodecMemo.bend as Probe

def ranks(+key: C.Key, +plan: F.Codec<key>, +reference: B.Table<C.width(key)>, words: +List<C.Board(key)>) -> Bool:
  match words:
    case []: True{}
    case Con{+word, rest}:
      Bool.and(Compare.same_rank(F.encode(key, plan, word), B.rank(C.width(key), reference, word)),
        ranks(key, plan, reference, rest))

def id_matches(+key: C.Key, +plan: F.Codec<key>, reference: B.Table<C.width(key)>, +id: Nat) -> Bool:
  Compare.same_word(C.width(key), F.decode(key, plan, id), B.select(C.width(key), reference, id))

def boundary(+key: C.Key, +plan: F.Codec<key>, +reference: B.Table<C.width(key)>) -> Bool:
  +total = B.count(C.width(key), reference)
  Bool.and(Nat.is_eq(total, F.capacity(key, plan)),
    Bool.and(id_matches(key, plan, reference, 0n),
      Bool.and(id_matches(key, plan, reference, Nat.sub(total, 1n)),
        id_matches(key, plan, reference, total))))

def all_ids(left: Nat, +key: C.Key, +plan: F.Codec<key>, +reference: B.Table<C.width(key)>, +id: Nat) -> Bool:
  match left:
    case 0n: id_matches(key, plan, reference, id)
    case 1n+k: Bool.and(id_matches(key, plan, reference, id), all_ids(k, key, plan, reference, 1n+id))

def exhaustive(+key: C.Key, compiled: Maybe<&2, F.Codec<key>>) -> Bool:
  match compiled:
    case None{}: False{}
    case Some{+plan}:
      +reference = B.build(~C.Key, ~C.structural, C.width(key), key, [])
      Bool.and(boundary(key, plan, reference),
        Bool.and(ranks(key, plan, reference, Compare.words(C.width(key))),
          all_ids(B.count(C.width(key), reference), key, plan, reference, 0n)))

def small(+key: C.Key) -> Bool:
  Bool.and(exhaustive(key, F.compile(key)), exhaustive(key, F.compile_cached(key, 10000n)))

def rank_selected(+key: C.Key, plan: F.Codec<key>, id: Nat, word: Maybe<&2, C.Board(key)>) -> Bool:
  match word:
    case None{}: False{}
    case Some{board}: Probe.matches(id, F.encode(key, plan, board))

def round_trip(+key: C.Key, +plan: F.Codec<key>, +id: Nat) -> Bool:
  rank_selected(key, plan, id, F.decode(key, plan, id))

def sample_ids(fuel: Nat, +key: C.Key, +plan: F.Codec<key>, +reference: B.Table<C.width(key)>, +total: Nat, +id: Nat) -> Bool:
  match fuel:
    case 0n: True{}
    case 1n+k:
      Bool.and(id_matches(key, plan, reference, id),
        Bool.and(round_trip(key, plan, id),
          sample_ids(k, key, plan, reference, total, Nat.mod(Nat.add(id, 2147483647n), total))))

def audit_level(+n: Nat, +rules: R.Rules, +cache: P.Cache, entries: +List<Maybe<&2, Reference.Entry<n, rules>>>) -> Bool:
  match entries:
    case []: True{}
    case Con{None{}, tail}: False{}
    case Con{Some{Reference.Cached{state, expected, exact}}, tail}:
      Bool.and(Nat.is_eq(F.count_with(rules, n, state, cache), expected), audit_level(n, rules, cache, tail))

def audit(+n: Nat, +rules: R.Rules, +cache: P.Cache, memo: Reference.Memo(n, rules)) -> Bool:
  match n memo:
    case 0n Unit{}: True{}
    case 1n++k Reference.Level{here, down}:
      Bool.and(audit_level(1n+k, rules, cache, Map.values(&2, Maybe<&2, Reference.Entry<1n+k, rules>>, here)),
        audit(k, rules, cache, down))

def audit_codec(+key: C.Key, plan: F.Codec<key>, codec: Reference.Codec<key>) -> Bool:
  F.Plan{rules, initial, total, cache} = plan
  Reference.Codec{Reference.Built{memo, count, exact}} = codec
  audit(C.width(key), R.rules(key), cache, memo)

def compare(+key: C.Key, compiled: Maybe<&2, F.Codec<key>>, +expected: Nat) -> IO(Unit):
  match compiled:
    case None{}: Probe.report(False{}, 0n)
    case Some{+plan}:
      +reference = M.build(key)
      +pass = Bool.and(Nat.is_eq(F.capacity(key, plan), expected),
        Bool.and(audit_codec(key, plan, Reference.build(key)),
          Bool.and(boundary(key, plan, reference), sample_ids(128n, key, plan, reference, expected, Nat.div(expected, 2n)))))
      Probe.report(pass, F.capacity(key, plan))

def named(+key: C.Key, budget: Nat, total: Nat) -> IO(Unit):
  compare(key, F.compile_cached(key, budget), total)

def guard_rejects(+key: C.Key, result: Maybe<&2, F.Codec<key>>) -> Bool:
  match result:
    case None{}: True{}
    case Some{plan}: False{}

def cap_control(+key: C.Key) -> Bool:
  guard_rejects(key, F.compile(key))

def basics() -> Bool:
  Bool.and(small(Fixtures.key(1n, 2n, 1n)),
    Bool.and(small(Fixtures.key(2n, 2n, 1n)),
      Bool.and(small(Fixtures.key(3n, 3n, 2n)),
        Bool.and(small(Fixtures.key(4n, 2n, 3n)), cap_control(Fixtures.key(10n, 5n, 1n))))))

def run(two: Bool, budget: Nat) -> IO(Unit):
  match two:
    case False{}: named(Probe.fixture(1n), budget, 58623895n)
    case True{}: named(Probe.fixture(2n), budget, 396487310n)

def on_basics(passes: Bool, two: Bool, budget: Nat) -> IO(Unit):
  match passes:
    case False{}: Probe.report(False{}, 0n)
    case True{}: run(two, budget)

def measure_ids(fuel: Nat, +key: C.Key, +plan: F.Codec<key>, +total: Nat, +id: Nat) -> Bool:
  match fuel:
    case 0n: True{}
    case 1n+k: Bool.and(round_trip(key, plan, id),
      measure_ids(k, key, plan, total, Nat.mod(Nat.add(id, 2147483647n), total)))

def measure(+key: C.Key, +iterations: Nat, compiled: Maybe<&2, F.Codec<key>>, +expected: Nat, slots: Nat) -> IO(Unit):
  match compiled:
    case None{}: Probe.report(False{}, 0n)
    case Some{+plan}:
      Probe.report(Bool.and(Nat.is_eq(F.coefficients(key, plan), slots),
        Bool.and(Nat.is_eq(F.capacity(key, plan), expected), measure_ids(iterations, key, plan, expected, 0n))), expected)

def measure_two(iterations: Nat, budget: Nat, slots: Nat) -> IO(Unit):
  +key = Probe.fixture(2n)
  measure(key, iterations, F.compile_cached(key, budget), 396487310n, slots)

def mode(capacity: Bool, queries: Bool, two: Bool, budget: Nat, slots: Nat) -> IO(Unit):
  match capacity queries:
    case True{} _: measure_two(0n, budget, slots)
    case False{} True{}: measure_two(512n, budget, slots)
    case False{} False{}: on_basics(basics(), two, budget)

def tall_fixture() -> IO(Unit):
  +key = Fixtures.key(6n, 6n, 3n)
  measure(key, 24n, F.compile_cached(key, 52464n), 18955444n, 52464n)

def cli(tall: Bool, cached: Bool, +command: String) -> IO(Unit):
  match tall cached:
    case True{} _: tall_fixture()
    case False{} False{}: mode(String.eq(command, "capacity"), String.eq(command, "queries"), String.eq(command, "two"), 0n, 0n)
    case False{} True{}: mode(String.eq(command, "capacity"), String.eq(command, "queries"), String.eq(command, "two"), 7260n, 7260n)

def reuse_checked(keeps_table: Bool, +key: C.Key, expected: Nat, plan: F.Codec<key>) -> IO(Unit):
  match keeps_table:
    case False{}: Probe.report(False{}, 0n)
    case True{}: compare(key, Some{plan}, expected)

def reused_case(+key: C.Key, +expected: Nat, plan: Maybe<&2, F.Codec<key>>) -> IO(Unit):
  match plan:
    case None{}: Probe.report(False{}, 0n)
    case Some{+compiled}:
      reuse_checked(Nat.is_eq(F.coefficients(key, compiled), 7260n), key, expected, compiled)

def reused_geometry(source: F.Codec<Probe.fixture(2n)>) -> IO(Unit):
  +key = Fixtures.key(6n, 3n, 1n)
  reused_case(key, 9879n, F.compile_reusing(key, Probe.fixture(2n), source))

def require_rejection(rejected: Bool) -> IO(Unit):
  match rejected:
    case True{}: IO.pure(Unit, Unit{})
    case False{}: Probe.report(False{}, 0n)

def reuse_suite(source: Maybe<&2, F.Codec<Probe.fixture(2n)>>) -> IO(Unit):
  match source:
    case None{}: Probe.report(False{}, 0n)
    case Some{+plan}:
      do IO<Unit>:
        require_rejection(guard_rejects(Probe.fixture(3n), F.restrict_holes(Probe.fixture(2n), 3n, plan)))
        reused_case(Probe.fixture(0n), 4358525n, F.restrict_holes(Probe.fixture(2n), 0n, plan))
        reused_case(Probe.fixture(1n), 58623895n, F.restrict_holes(Probe.fixture(2n), 1n, plan))
        reused_geometry(plan)

def rejected_cache(+cache: P.Cache) -> Bool:
  +key = Probe.fixture(2n)
  Bool.and(Nat.is_lt(0n, P.stored(cache)),
    Nat.is_eq(F.count_with(R.rules(key), C.width(key), R.initial(key), cache), 396487310n))

def coverage_probe() -> IO(Unit):
  +pass = Bool.and(rejected_cache(P.prepare(4n, 10n, 2n, 0n, 7260n)),
    Bool.and(rejected_cache(P.prepare(4n, 10n, 3n, 2n, 10890n)),
      Bool.and(rejected_cache(P.prepare(3n, 10n, 2n, 2n, 7260n)),
        rejected_cache(P.prepare(4n, 9n, 2n, 2n, 7260n)))))
  Probe.report(pass, 396487310n)

def dispatch(coverage: Bool, reuse: Bool, cached: Bool, +command: String) -> IO(Unit):
  match coverage reuse:
    case True{} _: coverage_probe()
    case False{} True{}: reuse_suite(F.compile_cached(Probe.fixture(2n), 7260n))
    case False{} False{}: cli(String.eq(command, "tall"), cached, command)

def launch_option(fallback: Bool, +option: String, +command: String) -> IO(Unit):
  match fallback:
    case True{}: measure_two(0n, 7259n, 0n)
    case False{}: dispatch(String.eq(command, "coverage"), String.eq(command, "reuse"), String.eq(option, "cached"), command)

def launch(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe, Con{command, Con{+option, rest}}}: launch_option(String.eq(option, "fallback"), option, command)
    case Con{exe, Con{+command, rest}}: dispatch(String.eq(command, "coverage"), String.eq(command, "reuse"), False{}, command)
    case _: on_basics(basics(), False{}, 0n)

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    launch(args)
