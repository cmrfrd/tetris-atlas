import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecPrefix.bend as Prefix
import ./CodecCapGeometryLaws.bend as Cut
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofWordLaws.bend as Word

# 342. Board words in catalog order for an arbitrary rectangle

def to_grid(+rows: Nat,+columns: Nat,reverse: +List<Word(columns)>) -> Grid.Grid(rows,columns):
  match rows reverse:
    case 0n _: Unit{}
    case 1n+k Nil{}: Grid.Line{Word.zero(columns),to_grid(k,columns,[])}
    case 1n+k Con{head,tail}: Grid.Line{head,to_grid(k,columns,tail)}

def flatten(+columns: Nat,+rows: Nat,grid: Grid.Grid(columns,rows)) -> Word(Nat.mul(columns,rows)):
  match columns grid:
    case 0n Unit{}: WNil{}
    case 1n++k Grid.Line{head,tail}: Prefix.join(rows,Nat.mul(k,rows),Word.flip(rows,head),flatten(k,rows,tail))

def split(+columns: Nat,+rows: Nat,word: Word(Nat.mul(columns,rows))) -> Grid.Grid(columns,rows):
  match columns:
    case 0n: Unit{}
    case 1n++k:
      Cut.use_cut(Grid.Grid(1n+k,rows),rows,Nat.mul(k,rows),Cut.cut_word(rows,Nat.mul(k,rows),word),
        +head => +tail => Grid.Line{Word.flip(rows,head),split(k,rows,tail)})

def encode(+rows: Nat,+columns: Nat,reverse: +List<Word(columns)>) -> Word(Nat.mul(columns,rows)):
  flatten(columns,rows,Grid.transpose(rows,columns,to_grid(rows,columns,reverse)))

def decode(+rows: Nat,+columns: Nat,word: Word(Nat.mul(columns,rows))) -> +List<Word(columns)>:
  Grid.row_words(rows,columns,Grid.transpose(columns,rows,split(columns,rows,word)))

# Guarantees: decoding produces exactly one full-width physical word per row in the rectangle.
# Why it matters: decoding can feed the trace occurrence theorem without a separate height assumption.
law codec_row_sweep_decoded_height:
  for +rows: Nat
  for +columns: Nat
  for +word: Word(Nat.mul(columns,rows))
  {List.length(&2,Word(columns),decode(rows,columns,word)) == rows : Nat}

# Guarantees: encoding the bottom-to-top rows of a full rectangle and decoding recovers all its rows in order.
# Why it matters: distinct accepted sweep traces give distinct catalog words.
law codec_row_sweep_decode_encode:
  for +rows: Nat
  for +columns: Nat
  for +reverse: +List<Word(columns)>
  for sized: {List.length(&2,Word(columns),reverse) == rows : Nat}
  {decode(rows,columns,encode(rows,columns,reverse)) == reverse : +List<Word(columns)>}

# Guarantees: every column-major board word is recovered exactly after decoding then encoding.
# Why it matters: every candidate in the prefix tree has a corresponding concrete row sequence.
law codec_row_sweep_encode_decode:
  for +rows: Nat
  for +columns: Nat
  for +word: Word(Nat.mul(columns,rows))
  {encode(rows,columns,decode(rows,columns,word)) == word : Word(Nat.mul(columns,rows))}

# Guarantees: catalog column extraction on an encoded row layout yields the transposed physical column masks in right-to-left order.
# Why it matters: native row replay can be related to the catalog's hole, cell and row-mask rules on the exact same cells.
law codec_row_sweep_catalog_columns:
  for +rows: Nat
  for +columns: Nat
  for +reverse: +List<Word(columns)>
  -word = encode(rows,columns,reverse)
  {Catalog.columns(columns,rows,Codec.collect(Nat.mul(columns,rows),[],word)) ==
    List.reverse(&2,U32,Grid.native_columns(columns,rows,Grid.transpose(rows,columns,to_grid(rows,columns,reverse)))) : +List<U32>}

# Guarantees: catalog measurement of a packed word equals measurement of its decoded physical rows.
# Why it matters: replay and the original catalog see the same hole count, cell population and row masks.
law codec_row_sweep_catalog_measure:
  for +rows: Nat
  for +columns: Nat
  for +word: Word(Nat.mul(columns,rows))
  -grid = to_grid(rows,columns,decode(rows,columns,word))
  {Catalog.measure(Catalog.columns(columns,rows,Codec.collect(Nat.mul(columns,rows),[],word))) ==
    Catalog.measure(Grid.native_columns(columns,rows,Grid.transpose(rows,columns,grid))) : Catalog.BoardStats}

# Guarantees: the decoded words are the rows of the reconstructed grid in replay order.
# Why it matters: grid-based admission laws apply to the row list consumed by replay.
law codec_row_sweep_decode_grid_rows:
  for +rows: Nat
  for +columns: Nat
  for +word: Word(Nat.mul(columns,rows))
  -decoded = decode(rows,columns,word)
  {Grid.row_words(rows,columns,to_grid(rows,columns,decoded)) == decoded : +List<Word(columns)>}
