import Base
import ./CodecArithmetic.bend as Fixture
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecModular.bend as M

def ranks_same(+columns: Nat, +rows: Nat, +codec: M.Codec<columns, rows>,
  +reference: C.Table<Nat.mul(columns, rows)>, pending: List<&2, Word(Nat.mul(columns, rows))>) -> Bool:
  match pending:
    case []: True{}
    case Con{+word, rest}:
      Bool.and(Fixture.same_rank(M.rank(columns, rows, codec, word), C.rank(Nat.mul(columns, rows), reference, word)),
        ranks_same(columns, rows, codec, reference, rest))

def selects_same(+columns: Nat, +rows: Nat, +codec: M.Codec<columns, rows>,
  +reference: C.Table<Nat.mul(columns, rows)>, +id: Nat) -> Bool:
  match id:
    case 0n: Fixture.same_word(Nat.mul(columns, rows), M.select(columns, rows, codec, 0n), C.select(Nat.mul(columns, rows), reference, 0n))
    case 1n+k:
      Bool.and(Fixture.same_word(Nat.mul(columns, rows), M.select(columns, rows, codec, 1n+k), C.select(Nat.mul(columns, rows), reference, 1n+k)),
        selects_same(columns, rows, codec, reference, k))

def compare(+columns: Nat, +rows: Nat, +codec: M.Codec<columns, rows>, +reference: C.Table<Nat.mul(columns, rows)>) -> Bool:
  +size = C.count(Nat.mul(columns, rows), reference)
  Bool.and(Nat.is_eq(M.size(columns, rows, codec), size),
    Bool.and(ranks_same(columns, rows, codec, reference, Fixture.words(Nat.mul(columns, rows))),
      selects_same(columns, rows, codec, reference, size)))

def fixture(+columns: Nat, +rows: Nat) -> Bool:
  +key = {Catalog.CodecKey{Catalog.Dimensions{columns, 20n}, rows, 0n} : Catalog.Key}
  compare(columns, rows, M.build(columns, rows), C.build(~Catalog.Key, ~Catalog.structural, Nat.mul(columns, rows), key, []))

# Complete word and ID comparisons with the independent structural builder.
law codec_modular_complete_fixtures:
  {fixture(3n, 2n) == True{} : Bool} &
  {fixture(2n, 3n) == True{} : Bool} &
  {fixture(4n, 2n) == True{} : Bool}

def codec_modular_complete_fixtures():
  ({==}, {==}, {==})
