import Base
import ./CodecArithmetic.bend as Compare
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecModular.bend as Native
import ../Tetris/CodecWide.bend as Wide
import ../Tetris/CodecWideCount.bend as W
import ../Tetris/CodecZero.bend as Zero

def key(columns: Nat, rows: Nat) -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{columns, 28n}, rows, 0n}

def same_count(left: W.Count, right: W.Count) -> Bool:
  Cmp.is_eq(W.cmp(left, right))

def matches(id: W.Count, actual: Maybe<&2, W.Count>) -> Bool:
  match actual:
    case None{}: False{}
    case Some{value}: same_count(id, value)

def check_board(+key: Catalog.Key, codec: Wide.Compiled<key>, id: W.Count, word: Maybe<&2, Catalog.Board(key)>) -> Bool:
  match word:
    case None{}: False{}
    case Some{board}: matches(id, Wide.encode(key, codec, board))

def round_trip(+key: Catalog.Key, +codec: Wide.Compiled<key>, +id: W.Count) -> Bool:
  check_board(key, codec, id, Wide.decode(key, codec, id))

def absent(-T: Data, result: Maybe<&2, T>) -> Bool:
  match result:
    case None{}: True{}
    case Some{value}: False{}

def probes(+key: Catalog.Key, +codec: Wide.Compiled<key>, +count: W.Count) -> Bool:
  Bool.and(round_trip(key, codec, W.zero()),
    Bool.and(round_trip(key, codec, W.Count{256n, 0n}),
      Bool.and(round_trip(key, codec, W.difference(count, W.one())),
        Bool.and(absent(Catalog.Board(key), Wide.decode(key, codec, count)),
          absent(Catalog.Board(key), Wide.decode(key, codec, W.Count{0n, W.radix()}))))))

def report(ok: Bool, size: W.Count) -> IO(Unit):
  match ok:
    case True{}: IO.print(String.append("wide codec count = ", W.show(size)))
    case False{}:
      do IO<Unit>:
        IO.print_err("wide count or ID check failed")
        IO.exit(1)

def dispatch_exact(+key: Catalog.Key, +codec: Zero.Codec<key>, +id: W.Count, word: Maybe<&2, Catalog.Board(key)>) -> Bool:
  match word:
    case None{}: False{}
    case Some{board}: matches(id, Zero.encode(key, codec, board))

def lower_uses_native(+key: Catalog.Key, compiled: Maybe<&2, Zero.Codec<key>>) -> Bool:
  match compiled:
    case Some{Zero.Native{+native}}:
      +codec = {Zero.Native{native} : Zero.Codec<key>}
      dispatch_exact(key, codec, W.one(), Zero.decode(key, codec, W.one()))
    case _: False{}

def larger_dispatch(+key: Catalog.Key, +count: W.Count, compiled: Maybe<&2, Zero.Codec<key>>) -> Bool:
  match compiled:
    case Some{Zero.Wide{+wide}}:
      +codec = {Zero.Wide{wide} : Zero.Codec<key>}
      +id = W.difference(count, W.one())
      Bool.and(same_count(count, Zero.capacity(key, codec)), dispatch_exact(key, codec, id, Zero.decode(key, codec, id)))
    case _: False{}

def native_limit_ok(+limit: Nat, +restored: Maybe<&2, Nat>) -> Bool:
  match restored:
    case None{}: False{}
    case Some{value}: Nat.is_eq(limit, value)

def native_limits() -> Bool:
  +limit = Nat.mul(16777215n, 16777217n)
  Bool.and(native_limit_ok(limit, W.to_native(W.from_nat(limit))),
    Bool.and(absent(Nat, W.to_native(W.Count{256n, 0n})), absent(Nat, W.to_native(W.Count{0n, W.radix()}))))

def large(+key: Catalog.Key, expected: W.Count, built: Maybe<&2, Wide.Compiled<key>>) -> IO(Unit):
  match built:
    case None{}:
      do IO<Unit>:
        IO.print_err("wide codec did not compile")
        IO.exit(1)
    case Some{+codec}:
      +actual = Wide.capacity(key, codec)
      report(Bool.and(same_count(actual, expected),
        Bool.and(larger_dispatch(key, actual, Zero.compile(key)), probes(key, codec, actual))), actual)

def verify_large(+key: Catalog.Key, expected: W.Count) -> IO(Unit):
  large(key, expected, Wide.compile(key))

def sample_ids(left: Nat, +key: Catalog.Key, +fast: Native.Compiled<key>, +wide: Wide.Compiled<key>,
  +capacity: Nat, +id: Nat) -> Bool:
  match left:
    case 0n: True{}
    case 1n+k:
      Bool.and(round_trip(key, wide, W.from_nat(id)),
        Bool.and(Compare.same_word(Catalog.width(key), Native.decode(key, fast, id), Wide.decode(key, wide, W.from_nat(id))),
          sample_ids(k, key, fast, wide, capacity, Nat.mod(Nat.add(id, 2147483647n), capacity))))

def paired(+key: Catalog.Key, fast: Maybe<&2, Native.Compiled<key>>, wide: Maybe<&2, Wide.Compiled<key>>) -> Bool:
  match fast wide:
    case Some{+fast} Some{+wide}:
      +n = Native.capacity(key, fast)
      Bool.and(same_count(Wide.capacity(key, wide), W.from_nat(n)), sample_ids(2000n, key, fast, wide, n, 0n))
    case _ _: False{}

def compatible(+key: Catalog.Key) -> Bool:
  paired(key, Native.compile(key), Wide.compile(key))

def report_compatibility(valid: Bool) -> IO(Unit):
  match valid:
    case True{}: IO.print("sampled IDs matched the native codec")
    case False{}: IO.exit(1)

def main() -> IO(Unit):
  do IO<Unit>:
    verify_large(key(12n, 28n), W.Count{27647n, Nat.add(Nat.mul(9315n, 100000000n), 55941085n)})
    verify_large(key(13n, 28n), W.Count{3418351n, Nat.add(Nat.mul(6181n, 100000000n), 40937165n)})
    verify_large(key(14n, 28n), W.Count{52522915n, Nat.add(Nat.mul(6557n, 100000000n), 37977629n)})
    report_compatibility(Bool.and(native_limits(), Bool.and(lower_uses_native(key(10n, 20n), Zero.compile(key(10n, 20n))),
      Bool.and(compatible(key(10n, 4n)), compatible(key(10n, 20n))))))
