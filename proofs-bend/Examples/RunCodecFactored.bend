import Base
import ../Tetris/BoardCodec.bend as B
import ../Tetris/CodecCatalog.bend as C
import ../Tetris/CodecFactored.bend as F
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
  exhaustive(key, F.compile(key))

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

def audit_level(+n: Nat, +rules: R.Rules, entries: +List<Maybe<&2, Reference.Entry<n, rules>>>) -> Bool:
  match entries:
    case []: True{}
    case Con{None{}, tail}: False{}
    case Con{Some{Reference.Cached{state, expected, exact}}, tail}:
      Bool.and(Nat.is_eq(F.count(rules, n, state), expected), audit_level(n, rules, tail))

def audit(+n: Nat, +rules: R.Rules, memo: Reference.Memo(n, rules)) -> Bool:
  match n memo:
    case 0n Unit{}: True{}
    case 1n++k Reference.Level{here, down}:
      Bool.and(audit_level(1n+k, rules, Map.values(&2, Maybe<&2, Reference.Entry<1n+k, rules>>, here)),
        audit(k, rules, down))

def audit_codec(+key: C.Key, codec: Reference.Codec<key>) -> Bool:
  Reference.Codec{Reference.Built{memo, count, exact}} = codec
  audit(C.width(key), R.rules(key), memo)

def compare(+key: C.Key, compiled: Maybe<&2, F.Codec<key>>, +expected: Nat) -> IO(Unit):
  match compiled:
    case None{}: Probe.report(False{}, 0n)
    case Some{+plan}:
      +reference = M.build(key)
      +pass = Bool.and(Nat.is_eq(F.capacity(key, plan), expected),
        Bool.and(audit_codec(key, Reference.build(key)),
          Bool.and(boundary(key, plan, reference), sample_ids(128n, key, plan, reference, expected, Nat.div(expected, 2n)))))
      Probe.report(pass, F.capacity(key, plan))

def named(+key: C.Key, total: Nat) -> IO(Unit):
  compare(key, F.compile(key), total)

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

def run(two: Bool) -> IO(Unit):
  match two:
    case False{}: named(Probe.fixture(1n), 58623895n)
    case True{}: named(Probe.fixture(2n), 396487310n)

def on_basics(passes: Bool, two: Bool) -> IO(Unit):
  match passes:
    case False{}: Probe.report(False{}, 0n)
    case True{}: run(two)

def measure_ids(fuel: Nat, +key: C.Key, +plan: F.Codec<key>, +total: Nat, +id: Nat) -> Bool:
  match fuel:
    case 0n: True{}
    case 1n+k: Bool.and(round_trip(key, plan, id),
      measure_ids(k, key, plan, total, Nat.mod(Nat.add(id, 2147483647n), total)))

def measure(+key: C.Key, +iterations: Nat, compiled: Maybe<&2, F.Codec<key>>, +expected: Nat) -> IO(Unit):
  match compiled:
    case None{}: Probe.report(False{}, 0n)
    case Some{+plan}:
      Probe.report(Bool.and(Nat.is_eq(F.capacity(key, plan), expected), measure_ids(iterations, key, plan, expected, 0n)), expected)

def measure_two(iterations: Nat) -> IO(Unit):
  +key = Probe.fixture(2n)
  measure(key, iterations, F.compile(key), 396487310n)

def mode(count_only: Bool, query_only: Bool, two: Bool) -> IO(Unit):
  match count_only query_only:
    case True{} _: measure_two(0n)
    case False{} True{}: measure_two(512n)
    case False{} False{}: on_basics(basics(), two)

def launch(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe, Con{+arg, rest}}: mode(String.eq(arg, "capacity"), String.eq(arg, "queries"), String.eq(arg, "two"))
    case _: on_basics(basics(), False{})

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    launch(args)
