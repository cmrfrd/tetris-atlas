import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecCatalog.bend as C

def flat() -> C.Key:
  C.CodecKey{C.Dimensions{2n, 20n}, 2n, 0n}

def one_hole() -> C.Key:
  C.CodecKey{C.Dimensions{2n, 20n}, 2n, 1n}

def wrong_native_height() -> C.Key:
  C.CodecKey{C.Dimensions{2n, 19n}, 2n, 1n}

def invalid_cap() -> C.Key:
  C.CodecKey{C.Dimensions{2n, 20n}, 1n, 1n}

def catalog() -> +List<C.Entry>:
  C.precompute(~C.structural, [flat(), one_hole(), invalid_cap()])

def flat_slot() -> Maybe<&2, C.Selection<flat()>>:
  C.lookup(flat(), catalog())

def one_hole_slot() -> Maybe<&2, C.Selection<one_hole()>>:
  C.lookup(one_hole(), catalog())

# Left column 01, right column 10, visited top-first in each column.
def diagonal() -> Word(4n):
  WCon{False{}, WCon{True{}, WCon{True{}, WCon{False{}, WNil{}}}}}

def size(+key: C.Key, selection: Maybe<&2, C.Selection<key>>) -> Nat:
  match selection:
    case None{}: 0n
    case Some{found}: Board.count(C.width(key), C.table_for(key, found))

law codec_catalog_small_counts:
  {size(flat(), flat_slot()) == 3n : Nat} &
  {size(one_hole(), one_hole_slot()) == 5n : Nat}

def codec_catalog_small_counts():
  ({==}, {==})

law codec_catalog_specialized_roundtrip:
  {C.encode(~flat(), ~flat_slot(), diagonal()) == None{} : Maybe<&2, C.BoardId<flat()>>} &
  {C.encode(~one_hole(), ~one_hole_slot(), diagonal()) == Some{C.Id{2n}} : Maybe<&2, C.BoardId<one_hole()>>} &
  {C.decode(~one_hole(), ~one_hole_slot(), C.Id{2n}) == Some{diagonal()} : Maybe<&2, Word(4n)>} &
  {C.decode(~one_hole(), ~one_hole_slot(), C.Id{5n}) == None{} : Maybe<&2, Word(4n)>}

def codec_catalog_specialized_roundtrip():
  ({==}, {==}, {==}, {==})

law codec_catalog_does_not_fall_back:
  {C.lookup(wrong_native_height(), catalog()) == None{} : Maybe<&2, C.Selection<wrong_native_height()>>} &
  {C.lookup(invalid_cap(), catalog()) == None{} : Maybe<&2, C.Selection<invalid_cap()>>}

def codec_catalog_does_not_fall_back():
  ({==}, {==})
