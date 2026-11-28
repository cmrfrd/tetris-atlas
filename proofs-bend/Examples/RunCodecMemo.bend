# Bounded native probes for positive hole budgets. One argument selects 2.
import Base
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecMemo.bend as M

def fixture(holes: Nat) -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{10n, 20n}, 4n, holes}

def matches(expected: Nat, ranked: Maybe<&2, Nat>) -> Bool:
  match ranked:
    case None{}: False{}
    case Some{id}: Nat.is_eq(expected, id)

def round_trip(+table: C.Table<40n>, id: Nat, selected: Maybe<&2, Word(40n)>) -> Bool:
  match selected:
    case None{}: False{}
    case Some{word}: matches(id, C.rank(40n, table, word))

def outside(selected: Maybe<&2, Word(40n)>) -> Bool:
  match selected:
    case None{}: True{}
    case Some{word}: False{}

def check(+table: C.Table<40n>, +count: Nat) -> Bool:
  +middle = Nat.div(count, 2n)
  +last = Nat.sub(count, 1n)
  Bool.and(round_trip(table, 0n, C.select(40n, table, 0n)),
    Bool.and(round_trip(table, middle, C.select(40n, table, middle)),
      Bool.and(round_trip(table, last, C.select(40n, table, last)), outside(C.select(40n, table, count)))))

def report(ok: Bool, count: Nat) -> IO(Unit):
  match ok:
    case False{}:
      do IO<Unit>:
        IO.print_err("memo codec ID probe failed")
        IO.exit(1)
    case True{}: IO.print(String.append("structural codec count = ", Nat.show(count)))

def probe(+table: C.Table<40n>, expected: Nat) -> IO(Unit):
  +count = C.count(40n, table)
  report(Bool.and(Nat.is_eq(count, expected), check(table, count)), count)

def run(two: Bool) -> IO(Unit):
  match two:
    case False{}: probe(M.build(fixture(1n)), 58623895n)
    case True{}: probe(M.build(fixture(2n)), 396487310n)

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    run(Nat.is_lt(1n, List.length(&1, String, args)))
