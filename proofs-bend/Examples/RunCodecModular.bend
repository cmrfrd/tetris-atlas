# Native checks for all three occupancy moduli and the capacity guard.
import Base
import ./CodecArithmetic.bend as Comparison
import ./CodecModular.bend as Fixture
import ./RunCodecHoleFree.bend as Probe
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecArithmetic.bend as A
import ../Tetris/CodecModular.bend as M

def encoded(+key: Catalog.Key, codec: M.Compiled<key>, id: Nat, board: Maybe<&2, Catalog.Board(key)>) -> Bool:
  match board:
    case None{}: False{}
    case Some{word}: Probe.matches_rank(id, M.encode(key, codec, word))

def round_trip(+key: Catalog.Key, +codec: M.Compiled<key>, +id: Nat) -> Bool:
  encoded(key, codec, id, M.decode(key, codec, id))

def sample(+key: Catalog.Key, +expected: Nat, loaded: Maybe<&2, M.Compiled<key>>) -> Bool:
  match loaded:
    case None{}: False{}
    case Some{+codec}:
      +n = Catalog.width(key)
      Bool.and(Nat.is_eq(M.capacity(key, codec), expected),
        Bool.and(round_trip(key, codec, 0n),
          Bool.and(round_trip(key, codec, Nat.div(expected, 2n)),
            Bool.and(round_trip(key, codec, Nat.sub(expected, 1n)),
              Bool.and(Probe.outside(n, M.decode(key, codec, expected)),
                Probe.outside(n, M.decode(key, codec, Nat.mul(16777215n, 16777217n))))))))

def admitted(+columns: Nat, +rows: Nat, expected: Nat) -> Bool:
  +key = {Catalog.CodecKey{Catalog.Dimensions{columns, 28n}, rows, 0n} : Catalog.Key}
  sample(key, expected, M.compile(key))

def declined(-key: Catalog.Key, result: Maybe<&2, M.Compiled<key>>) -> Bool:
  match result:
    case None{}: True{}
    case Some{codec}: False{}

def rejects(+key: Catalog.Key) -> Bool:
  declined(key, M.compile(key))

def boundary() -> Bool:
  Bool.and(admitted(10n, 26n, Nat.add(Nat.mul(323620n, 100000000n), 18220637n)),
    rejects(Catalog.CodecKey{Catalog.Dimensions{10n, 28n}, 27n, 0n}))

def checks() -> Bool:
  Bool.and(admitted(7n, 20n, 521088541n),
    Bool.and(admitted(8n, 8n, 6567377n),
      Bool.and(admitted(10n, 20n, Nat.add(Nat.mul(32199n, 100000000n), 40489101n)),
        Bool.and(boundary(), Bool.and(rejects(Catalog.CodecKey{Catalog.Dimensions{14n, 28n}, 28n, 0n}),
          Bool.and(rejects(Catalog.CodecKey{Catalog.Dimensions{10n, 28n}, 4n, 1n}),
            rejects(Catalog.CodecKey{Catalog.Dimensions{15n, 28n}, 4n, 0n})))))))

def same_ids(fuel: Nat, +rows: Nat, +original: A.Cursor, +updated: M.Codec<10n, rows>, +capacity: Nat, +id: Nat) -> Bool:
  match fuel:
    case 0n: True{}
    case 1n+k:
      +width = Nat.mul(10n, rows)
      Bool.and(Comparison.same_word(width, A.select(width, original, id), M.select(10n, rows, updated, id)),
        same_ids(k, rows, original, updated, capacity, Nat.mod(Nat.add(id, 2147483647n), capacity)))

def same_ids_at(+rows: Nat, capacity: Nat) -> Bool:
  same_ids(30000n, rows, A.initial(10n, rows), M.build(10n, rows), capacity, 0n)

def compatibility() -> Bool:
  Bool.and(Fixture.fixture(4n, 4n), Bool.and(same_ids_at(4n, 4358525n),
    same_ids_at(20n, Nat.add(Nat.mul(32199n, 100000000n), 40489101n))))

def report(ok: Bool) -> IO(Unit):
  match ok:
    case True{}: IO.print("modular codec probes passed for moduli 1, 2 and 4 with exact ID comparisons")
    case False{}:
      do IO<Unit>:
        IO.print_err("modular codec probe failed")
        IO.exit(1)

def main() -> IO(Unit):
  report(Bool.and(checks(), compatibility()))
