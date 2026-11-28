# Native probes for the 10x4 positive-hole fixtures. One argument selects 2.
import Base
import ./CodecArithmetic.bend as Compare
import ./CodecMass.bend as Fixture
import ./RunCodecMemo.bend as Probe
import ../Tetris/CodecMass.bend as M
import ../Tetris/CodecMemo.bend as Tree
import ../Tetris/BoardCodec.bend as C

def round_trip(+holes: Nat, +codec: M.Codec<Probe.fixture(holes)>, id: Nat,
  selected: Maybe<&2, Word(40n)>) -> Bool:
  match selected:
    case None{}: False{}
    case Some{word}: Probe.matches(id, M.encode(Probe.fixture(holes), codec, word))

def check_id(+holes: Nat, +codec: M.Codec<Probe.fixture(holes)>, +id: Nat) -> Bool:
  round_trip(holes, codec, id, M.decode(Probe.fixture(holes), codec, id))

def check(+holes: Nat, +codec: M.Codec<Probe.fixture(holes)>, +count: Nat) -> Bool:
  Bool.and(check_id(holes, codec, 0n),
    Bool.and(check_id(holes, codec, Nat.div(count, 2n)),
      Bool.and(check_id(holes, codec, Nat.sub(count, 1n)), Probe.outside(M.decode(Probe.fixture(holes), codec, count)))))

def probe(+holes: Nat, +codec: M.Codec<Probe.fixture(holes)>, expected: Nat) -> IO(Unit):
  +count = M.size(Probe.fixture(holes), codec)
  Probe.report(Bool.and(Nat.is_eq(count, expected), check(holes, codec, count)), count)

def run(two: Bool) -> IO(Unit):
  match two:
    case False{}: probe(1n, M.build(Probe.fixture(1n)), 58623895n)
    case True{}: probe(2n, M.build(Probe.fixture(2n)), 396487310n)

def exact_ids(fuel: Nat, +holes: Nat, +codec: M.Codec<Probe.fixture(holes)>, +tree: C.Table<40n>,
  +capacity: Nat, +id: Nat) -> Bool:
  match fuel:
    case 0n: True{}
    case 1n+k:
      Bool.and(Compare.same_word(40n, M.decode(Probe.fixture(holes), codec, id), C.select(40n, tree, id)),
        exact_ids(k, holes, codec, tree, capacity, Nat.mod(Nat.add(id, 2147483647n), capacity)))

def compare(+holes: Nat, capacity: Nat) -> Bool:
  +key = Probe.fixture(holes)
  exact_ids(2000n, holes, M.build(key), Tree.build(key), capacity, 0n)

def agree() -> Bool:
  Bool.and(Fixture.agrees(Fixture.key(4n, 2n, 2n)),
    Bool.and(compare(1n, 58623895n), compare(2n, 396487310n)))

def report_agreement(pass: Bool) -> IO(Unit):
  match pass:
    case True{}: IO.print("count-only codec matched the reference IDs")
    case False{}:
      do IO<Unit>:
        IO.print_err("count-only codec ID comparison failed")
        IO.exit(1)

def with_mode(two: Bool, compare_ids: Bool) -> IO(Unit):
  match two compare_ids:
    case True{} _: run(True{})
    case False{} True{}: report_agreement(agree())
    case False{} False{}:
      do IO<Unit>:
        IO.print_err("usage: mass [two|compare]")
        IO.exit(2)

def launch(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe, Con{+mode, rest}}: with_mode(String.eq(mode, "two"), String.eq(mode, "compare"))
    case _: run(False{})

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    launch(args)
