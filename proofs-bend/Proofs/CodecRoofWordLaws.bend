import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ./CodecCapCarrierLaws.bend as Carrier
import ./CodecCapGeometryLaws.bend as Geometry
import ./CodecRoofGridLaws.bend as Grid
import ./CodecMaskLayoutLaws.bend as Mask

# 280. Physical boards in the reference codec's word order

# Native column words are bottom-first. The codec visits each column top-first.
def snoc(n: Nat,+bit: Bool,w: Word(n)) -> Word(1n+n):
  match n w:
    case 0n WNil{}: WCon{bit,WNil{}}
    case 1n+k WCon{b,tail}: WCon{b,snoc(k,bit,tail)}

def flip(n: Nat,w: Word(n)) -> Word(n):
  match n w:
    case 0n WNil{}: WNil{}
    case 1n++k WCon{b,tail}: snoc(k,b,flip(k,tail))

def to_columns(n: Nat,grid: Grid.Grid(n,20n)) -> Geometry.Columns(n):
  match n grid:
    case 0n Unit{}: Unit{}
    case 1n++k Grid.Line{head,tail}: Geometry.ColumnCons{flip(20n,head),to_columns(k,tail)}

def from_columns(n: Nat,columns: Geometry.Columns(n)) -> Grid.Grid(n,20n):
  match n columns:
    case 0n Unit{}: Unit{}
    case 1n++k Geometry.ColumnCons{head,tail}: Grid.Line{flip(20n,head),from_columns(k,tail)}

def encode(+n: Nat,grid: Grid.Grid(n,20n)) -> Word(Nat.mul(n,20n)):
  Carrier.flatten(n,to_columns(n,grid))

def decode(+n: Nat,word: Word(Nat.mul(n,20n))) -> Grid.Grid(n,20n):
  from_columns(n,Geometry.split_columns(n,word))

# Guarantees: encoding and decoding preserve all physical cells at any column count.
# Why it matters: the counted grid population can be moved to codec words without merging boards.
law codec_roof_word_decode_encode:
  for +n: Nat
  for +grid: Grid.Grid(n,20n)
  {decode(n,encode(n,grid)) == grid : Grid.Grid(n,20n)}

# Guarantees: decoding then encoding recovers every word in the same order.
# Why it matters: every candidate in the structural tree names one physical board in the grid.
law codec_roof_word_encode_decode:
  for +n: Nat
  for +word: Word(Nat.mul(n,20n))
  {encode(n,decode(n,word)) == word : Word(Nat.mul(n,20n))}

# Guarantees: catalog structure is computed on exactly the grid's physical columns.
# Why it matters: scanning columns backwards preserves full rows, covered rows, cells and holes.
law codec_roof_word_catalog_stats:
  for +word: Word(200n)
  {Catalog.measure(Catalog.columns(10n,20n,Codec.collect(200n,[],word))) ==
    Catalog.measure(Grid.native_columns(10n,20n,decode(10n,word))) : Catalog.BoardStats}

# The reference builder passes the visited bits in reverse order.
def from_collected(+n: Nat,bits: +List<Bool>) -> Word(n):
  flip(n,Mask.physical_bits(n,n,bits))

# Guarantees: the reversed list passed by the builder restores exactly the visited word.
# Why it matters: a codec predicate written on typed words can be applied at the actual reference leaves.
law codec_roof_word_from_collected:
  for +n: Nat
  for +word: Word(n)
  {from_collected(n,Codec.collect(n,[],word)) == word : Word(n)}
