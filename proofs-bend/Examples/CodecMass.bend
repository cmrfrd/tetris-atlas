import Base
import ./CodecArithmetic.bend as Compare
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecMass.bend as M
import ../Tetris/CodecMemo.bend as Tree
import ../Tetris/CodecResidual.bend as R

def key(columns: Nat, rows: Nat, holes: Nat) -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{columns, 20n}, rows, holes}

def elementary() -> R.Rules:
  R.Rules{1n, 1}

def current() -> R.State:
  R.Live{0, 0, 0, 0, 0}

def misplaced() -> M.Memo(1n, elementary()):
  M.Level{Map.set(&2, Maybe<&2, M.Entry<1n, elementary()>>,
    Map.new(&2, Maybe<&2, M.Entry<1n, elementary()>>), Tree.key(elementary(), current()),
    Some{M.Cached{R.Rejected{}, 0n, {==}}}), Unit{}}

def ranks_same(+key: Catalog.Key, +codec: M.Codec<key>, +reference: C.Table<Catalog.width(key)>,
  words: List<&2, Catalog.Board(key)>) -> Bool:
  match words:
    case []: True{}
    case Con{+word, rest}:
      Bool.and(Compare.same_rank(M.encode(key, codec, word), C.rank(Catalog.width(key), reference, word)),
        ranks_same(key, codec, reference, rest))

def selects_same(+key: Catalog.Key, +codec: M.Codec<key>, +reference: C.Table<Catalog.width(key)>, +id: Nat) -> Bool:
  match id:
    case 0n: Compare.same_word(Catalog.width(key), M.decode(key, codec, 0n), C.select(Catalog.width(key), reference, 0n))
    case 1n+k:
      Bool.and(Compare.same_word(Catalog.width(key), M.decode(key, codec, 1n+k), C.select(Catalog.width(key), reference, 1n+k)),
        selects_same(key, codec, reference, k))

def compare(+key: Catalog.Key, +codec: M.Codec<key>, +reference: C.Table<Catalog.width(key)>) -> Bool:
  +n = Catalog.width(key)
  +count = C.count(n, reference)
  Bool.and(Nat.is_eq(M.size(key, codec), count),
    Bool.and(ranks_same(key, codec, reference, Compare.words(n)), selects_same(key, codec, reference, count)))

def agrees(+key: Catalog.Key) -> Bool:
  compare(key, M.build(key), C.build(~Catalog.Key, ~Catalog.structural, Catalog.width(key), key, []))

law codec_mass_fixture_ids:
  {agrees(key(2n, 2n, 1n)) == True{} : Bool} &
  {agrees(key(3n, 2n, 1n)) == True{} : Bool}

def codec_mass_fixture_ids():
  ({==}, {==})

law codec_mass_fixture_miskeyed:
  {M.count(1n, elementary(), current(), misplaced()) == 2n : Nat}

def codec_mass_fixture_miskeyed():
  {==}
