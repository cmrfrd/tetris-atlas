import Base
import ./RunCodecMemo.bend as Probe
import ./CodecArithmetic.bend as Compare
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecMemo.bend as Tree
import ../Tetris/CodecPacked.bend as P

def matched(+holes: Nat, id: Nat, encoded: P.Codec<Probe.fixture(holes)> & Maybe<&2, Nat>) ->
  P.Codec<Probe.fixture(holes)> & Bool:
  (codec, actual) = encoded
  (codec, Probe.matches(id, actual))

def check_board(+holes: Nat, codec: P.Codec<Probe.fixture(holes)>, id: Nat, board: Maybe<&2, Word(40n)>) ->
  P.Codec<Probe.fixture(holes)> & Bool:
  match board:
    case None{}: (codec, False{})
    case Some{word}: matched(holes, id, P.encode(Probe.fixture(holes), codec, word))

def round_trip(+holes: Nat, +id: Nat, decoded: P.Codec<Probe.fixture(holes)> & Maybe<&2, Word(40n)>) ->
  P.Codec<Probe.fixture(holes)> & Bool:
  (codec, board) = decoded
  check_board(holes, codec, id, board)

def check_id(+holes: Nat, codec: P.Codec<Probe.fixture(holes)>, +id: Nat) -> P.Codec<Probe.fixture(holes)> & Bool:
  round_trip(holes, id, P.decode(Probe.fixture(holes), codec, id))

def continue_probe(+holes: Nat, result: P.Codec<Probe.fixture(holes)> & Bool,
  next: P.Codec<Probe.fixture(holes)> -> P.Codec<Probe.fixture(holes)> & Bool) -> P.Codec<Probe.fixture(holes)> & Bool:
  (codec, ok) = result
  match ok:
    case False{}: (codec, False{})
    case True{}: next(codec)

def after_boundary(+holes: Nat, decoded: P.Codec<Probe.fixture(holes)> & Maybe<&2, Word(40n)>) ->
  P.Codec<Probe.fixture(holes)> & Bool:
  (codec, board) = decoded
  (codec, Probe.outside(board))

def filled(+n: Nat) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+k: WCon{True{}, filled(k)}

def rejects_filled(+holes: Nat, encoded: P.Codec<Probe.fixture(holes)> & Maybe<&2, Nat>) ->
  P.Codec<Probe.fixture(holes)> & Bool:
  match encoded:
    case Tuple{codec, None{}}: (codec, True{})
    case Tuple{codec, Some{id}}: (codec, False{})

def probes(+holes: Nat, codec: P.Codec<Probe.fixture(holes)>, +count: Nat) -> P.Codec<Probe.fixture(holes)> & Bool:
  continue_probe(holes, check_id(holes, codec, 0n), first =>
    continue_probe(holes, check_id(holes, first, Nat.div(count, 2n)), middle =>
      continue_probe(holes, check_id(holes, middle, Nat.sub(count, 1n)), last =>
        continue_probe(holes, after_boundary(holes, P.decode(Probe.fixture(holes), last, count)), codec =>
          rejects_filled(holes, P.encode(Probe.fixture(holes), codec, filled(40n)))))))

def equal_one(+holes: Nat, expected: Maybe<&2, Word(40n)>, result: P.Codec<Probe.fixture(holes)> & Maybe<&2, Word(40n)>) ->
  P.Codec<Probe.fixture(holes)> & Bool:
  (codec, actual) = result
  (codec, Compare.same_word(40n, actual, expected))

def equal_ids(steps: Nat, +holes: Nat, +expected: C.Table<40n>, +count: Nat, +id: Nat, codec: P.Codec<Probe.fixture(holes)>) ->
  P.Codec<Probe.fixture(holes)> & Bool:
  match steps:
    case 0n: (codec, True{})
    case 1n+k:
      continue_probe(holes, equal_one(holes, C.select(40n, expected, id), P.decode(Probe.fixture(holes), codec, id)),
        next => equal_ids(k, holes, expected, count, Nat.mod(Nat.add(id, 2147483647n), count), next))

def optional_probe(+holes: Nat, codec: P.Codec<Probe.fixture(holes)>, count: Nat, compare: Bool) -> P.Codec<Probe.fixture(holes)> & Bool:
  match compare:
    case False{}: (codec, True{})
    case True{}: equal_ids(2000n, holes, Tree.build(Probe.fixture(holes)), count, 0n, codec)

def link_limit(split: Nat & Nat) -> Bool:
  (high, low) = split
  Bool.and(Nat.is_eq(high, 16777215n), Nat.is_eq(low, 16777215n))

def report(+holes: Nat, +count: Nat, expected: Nat, nodes: Nat, result: P.Codec<Probe.fixture(holes)> & Bool) -> IO(Unit):
  (codec, passed) = result
  do IO<Unit>:
    IO.print(String.append("packed decision records = ", Nat.show(nodes)))
    Probe.report(Bool.and(Nat.is_eq(count, expected), Bool.and(passed,
      link_limit(Nat.divmod(P.join_links(P.radix(), 16777215n, 16777215n), P.radix())))), count)

def preview(+holes: Nat, +expected: Nat, compare: Bool, built: Maybe<&1, P.Codec<Probe.fixture(holes)>>) -> IO(Unit):
  match built:
    case None{}:
      do IO<Unit>:
        IO.print_err("packed codec did not build")
        IO.exit(1)
    case Some{P.Codec{table, root, +count, +used}}:
      report(holes, count, expected, used, continue_probe(holes, probes(holes, P.Codec{table, root, count, used}, count),
        next => optional_probe(holes, next, count, compare)))

def run(two: Bool, compare: Bool) -> IO(Unit):
  match two:
    case False{}: preview(1n, 58623895n, compare, P.build(Probe.fixture(1n)))
    case True{}: preview(2n, 396487310n, compare, P.build(Probe.fixture(2n)))

def launch(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe, Con{two, Con{check, rest}}}: run(String.eq(two, "two"), String.eq(check, "compare"))
    case Con{exe, Con{two, rest}}: run(String.eq(two, "two"), False{})
    case _: run(False{}, False{})

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    launch(args)
