import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecMass.bend as Reference
import ../Tetris/CodecMemo.bend as Memo
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecArithmetic.bend as Compare
import ./CodecMass.bend as Fixtures
import ./RunCodecMemo.bend as Probe

def audit_level(+n: Nat, +rules: Residual.Rules, entries: +List<Maybe<&2, Reference.Entry<n, rules>>>) -> Bool:
  match entries:
    case []: True{}
    case Con{None{}, tail}: False{}
    case Con{Some{Reference.Cached{state, expected, exact}}, tail}:
      Bool.and(Nat.is_eq(Sweep.count(rules, n, state), expected), audit_level(n, rules, tail))

def audit(+n: Nat, +rules: Residual.Rules, memo: Reference.Memo(n, rules)) -> Bool:
  match n memo:
    case 0n Unit{}: True{}
    case 1n++k Reference.Level{here, down}:
      Bool.and(audit_level(1n+k, rules, Map.values(&2, Maybe<&2, Reference.Entry<1n+k, rules>>, here)), audit(k, rules, down))

def audit_codec(+key: Catalog.Key, codec: Reference.Codec<key>) -> Bool:
  Reference.Codec{Reference.Built{memo, count, exact}} = codec
  audit(Catalog.width(key), Residual.rules(key), memo)

def rank_matches(+key: Catalog.Key, +plan: Sweep.Codec<key>, +reference: Board.Table<Catalog.width(key)>, words: +List<Catalog.Board(key)>) -> Bool:
  match words:
    case []: True{}
    case Con{+word, rest}:
      Bool.and(Compare.same_rank(Sweep.encode(key, plan, word), Board.rank(Catalog.width(key), reference, word)),
        rank_matches(key, plan, reference, rest))

def id_matches(+key: Catalog.Key, plan: Sweep.Codec<key>, reference: Board.Table<Catalog.width(key)>, +id: Nat) -> Bool:
  Compare.same_word(Catalog.width(key), Sweep.decode(key, plan, id), Board.select(Catalog.width(key), reference, id))

def all_ids(left: Nat, +key: Catalog.Key, +plan: Sweep.Codec<key>, +reference: Board.Table<Catalog.width(key)>, +id: Nat) -> Bool:
  match left:
    case 0n: id_matches(key, plan, reference, id)
    case 1n+k: Bool.and(id_matches(key, plan, reference, id), all_ids(k, key, plan, reference, 1n+id))

def small_fixture(+key: Catalog.Key, compiled: Maybe<&2, Sweep.Codec<key>>) -> Bool:
  match compiled:
    case None{}: False{}
    case Some{+plan}:
      +reference = Board.build(~Catalog.Key, ~Catalog.structural, Catalog.width(key), key, [])
      +expected = Board.count(Catalog.width(key), reference)
      Bool.and(Nat.is_eq(expected, Sweep.capacity(key, plan)),
        Bool.and(rank_matches(key, plan, reference, Compare.words(Catalog.width(key))), all_ids(expected, key, plan, reference, 0n)))

def small(+key: Catalog.Key) -> Bool:
  small_fixture(key, Sweep.compile(key))

def at_boundary(+columns: Nat, +cap: Nat) -> Bool:
  Bool.and(small(Fixtures.key(columns, 3n, cap)), small(Fixtures.key(columns, 3n, Nat.sub(cap, 1n))))

# On a 2x2 board the first column 01 leaves exactly one legal
# second column at cap one. That column, 10, requires a hole.
def after_first_column(holes: Nat, expected: Nat) -> Bool:
  +key = Fixtures.key(2n, 2n, holes)
  +rules = Residual.rules(key)
  prefix = Residual.step(rules, 2n, Residual.step(rules, 3n, Residual.initial(key), False{}), True{})
  Nat.is_eq(Sweep.count(rules, 2n, prefix), expected)

def saturation() -> Bool:
  Bool.and(after_first_column(0n, 0n), Bool.and(after_first_column(1n, 1n),
    Bool.and(at_boundary(2n, 4n), Bool.and(at_boundary(3n, 6n), at_boundary(4n, 8n)))))


def rejected(-key: Catalog.Key, candidate: Maybe<&2, Sweep.Codec<key>>) -> Bool:
  match candidate:
    case None{}: True{}
    case Some{plan}: False{}

def cap_control(+key: Catalog.Key) -> Bool:
  rejected(key, Sweep.compile(key))

def basics() -> Bool:
  Bool.and(small(Fixtures.key(1n, 2n, 1n)),
    Bool.and(small(Fixtures.key(2n, 2n, 1n)),
      Bool.and(small(Fixtures.key(3n, 3n, 2n)),
        Bool.and(small(Fixtures.key(4n, 2n, 3n)), cap_control(Fixtures.key(10n, 5n, 2n))))))

def rank_selected(+key: Catalog.Key, plan: Sweep.Codec<key>, id: Nat, word: Maybe<&2, Catalog.Board(key)>) -> Bool:
  match word:
    case None{}: False{}
    case Some{board}: Probe.matches(id, Sweep.encode(key, plan, board))

def round_trip(+key: Catalog.Key, +plan: Sweep.Codec<key>, +id: Nat) -> Bool:
  rank_selected(key, plan, id, Sweep.decode(key, plan, id))

def sample(left: Nat, +key: Catalog.Key, +plan: Sweep.Codec<key>, +reference: Board.Table<Catalog.width(key)>,
  +capacity: Nat, +id: Nat) -> Bool:
  match left:
    case 0n: True{}
    case 1n+k:
      Bool.and(id_matches(key, plan, reference, id),
        Bool.and(round_trip(key, plan, id), sample(k, key, plan, reference, capacity, Nat.mod(Nat.add(id, 2147483647n), capacity))))

def fixture(+key: Catalog.Key, compiled: Maybe<&2, Sweep.Codec<key>>) -> IO(Unit):
  match compiled:
    case None{}: Probe.report(False{}, 0n)
    case Some{+plan}:
      +reference = Memo.build(key)
      +expected = Board.count(Catalog.width(key), reference)
      Probe.report(Bool.and(Nat.is_eq(expected, Sweep.capacity(key, plan)),
        Bool.and(id_matches(key, plan, reference, 0n),
          Bool.and(id_matches(key, plan, reference, Nat.sub(expected, 1n)),
            Bool.and(id_matches(key, plan, reference, expected),
              Bool.and(sample(128n, key, plan, reference, expected, Nat.div(expected, 2n)),
                audit_codec(key, Reference.build(key))))))), expected)

def measure_ids(fuel: Nat, +key: Catalog.Key, +plan: Sweep.Codec<key>, +total: Nat, +id: Nat) -> Bool:
  match fuel:
    case 0n: True{}
    case 1n+k: Bool.and(round_trip(key, plan, id),
      measure_ids(k, key, plan, total, Nat.mod(Nat.add(id, 2147483647n), total)))

def measure(+key: Catalog.Key, compiled: Maybe<&2, Sweep.Codec<key>>) -> IO(Unit):
  match compiled:
    case None{}: Probe.report(False{}, 0n)
    case Some{+plan}:
      +expected = {396487310n : Nat}
      Probe.report(Bool.and(Nat.is_eq(Sweep.capacity(key, plan), expected), measure_ids(512n, key, plan, expected, 0n)), expected)

def compare(+key: Catalog.Key) -> IO(Unit):
  fixture(key, Sweep.compile(key))

def queries() -> IO(Unit):
  +key = Probe.fixture(2n)
  measure(key, Sweep.compile(key))

def cli(run_queries: Bool, larger: Bool, tall: Bool) -> IO(Unit):
  match run_queries larger tall:
    case True{} _ _: queries()
    case False{} True{} _: compare(Fixtures.key(9n, 5n, 2n))
    case False{} False{} True{}: compare(Fixtures.key(6n, 6n, 3n))
    case False{} False{} False{}: compare(Probe.fixture(2n))

def report_basics(ok: Bool) -> IO(Unit):
  match ok:
    case False{}: Probe.report(False{}, 0n)
    case True{}: IO.print("row sweep small fixtures match")

def run(args: List<String>) -> IO(Unit):
  match args:
    case Nil{}: compare(Probe.fixture(2n))
    case Con{"small", tail}: report_basics(basics())
    case Con{"saturation", tail}: report_basics(saturation())
    case Con{+command, tail}: cli(String.eq(command, "queries"), String.eq(command, "larger"), String.eq(command, "tall"))

def skip_program(args: List<String>) -> IO(Unit):
  match args:
    case Nil{}: run([])
    case Con{program, rest}: run(rest)

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    skip_program(args)
