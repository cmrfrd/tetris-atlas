import Base
import ./RunCodecMemo.bend as Probe
import ./RunCodecPacked.bend as PackedProbe
import ./CodecImageCheck.bend as Fixture
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecImageCheck.bend as V
import ../Tetris/CodecPacked.bend as P
import ../Tetris/CodecMemo.bend as Tree
import ../Tetris/CodecPackedSnapshot.bend as Snapshot

def report(+holes: Nat, +expected: Nat, start: Nat, checked: Maybe<&1, V.Verified<Probe.fixture(holes)>>) -> IO(Unit):
  match checked:
    case None{}:
      do IO<Unit>:
        IO.print_err("packed image replay failed")
        IO.exit(1)
    case Some{V.Verified{table, root, +count, +used, visited, exact}}:
      do IO<Unit>:
        end : Nat <- IO.now()
        IO.print(String.append("verification interval ms = ", Nat.show(Nat.sub(end, start))))
        IO.print(String.append("checked residual states = ", Nat.show(visited)))
        PackedProbe.report(holes, count, expected, used, PackedProbe.continue_probe(
          holes, PackedProbe.probes(holes, P.Codec{table, root, count, used}, count),
          next => PackedProbe.equal_ids(2000n, holes, Tree.build(Probe.fixture(holes)), count, 0n, next)))

def check_raw(+holes: Nat, expected: Nat, image: Snapshot.Snapshot) -> IO(Unit):
  do IO<Unit>:
    start : Nat <- IO.now()
    report(holes, expected, start, Snapshot.load(Probe.fixture(holes), image, 20000n, 100000n))

def check_built(+holes: Nat, expected: Nat, codec: P.Codec<Probe.fixture(holes)>, snapshot: Bool) -> IO(Unit):
  match snapshot:
    case False{}:
      do IO<Unit>:
        start : Nat <- IO.now()
        report(holes, expected, start, V.verify(Probe.fixture(holes), codec, 100000n))
    case True{}:
      check_raw(holes, expected, Snapshot.freeze(Probe.fixture(holes), codec))

def verify_built(+holes: Nat, +expected: Nat, snapshot: Bool, pressed: Maybe<&1, P.Codec<Probe.fixture(holes)>>) -> IO(Unit):
  match pressed:
    case None{}:
      do IO<Unit>:
        IO.print_err("packed image did not build")
        IO.exit(1)
    case Some{codec}: check_built(holes, expected, codec, snapshot)

def run(two: Bool, snapshot: Bool) -> IO(Unit):
  match two:
    case False{}: verify_built(1n, 58623895n, snapshot, P.build(Probe.fixture(1n)))
    case True{}: verify_built(2n, 396487310n, snapshot, P.build(Probe.fixture(2n)))

def launch(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe, Con{holes, Con{mode, rest}}}: run(String.eq(holes, "two"), String.eq(mode, "snapshot"))
    case Con{exe, Con{holes, rest}}: run(String.eq(holes, "two"), False{})
    case _: run(False{}, False{})

def fail_header(rejected: Bool) -> IO(Unit):
  match rejected:
    case True{}: IO.print("oversized image header rejected")
    case False{}: IO.exit(1)

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    fail_header(Bool.not(Fixture.passes(16n, Fixture.primary(3n, 1n, Nat.mul(16777215n, 16777217n)))))
    launch(args)
