import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ./CodecCapGeometryLaws.bend as Split
import ./CodecPrefixChargeLaws.bend as Prefix
import ./CodecResidualColumnsLaws.bend as Columns

# 312. Completed flat words and structural catalog statistics

def layout(+rows: Nat,+columns: Nat,word: Word(Nat.mul(columns,rows))) -> +List<Word(rows)>:
  match columns:
    case 0n: []
    case 1n+k:
      Split.use_cut(+List<Word(rows)>,rows,Nat.mul(k,rows),Split.cut_word(rows,Nat.mul(k,rows),word),
        +head => +tail => Con{head,layout(rows,k,tail)})

def add_word(+rows: Nat,word: Word(rows),stats: Catalog.BoardStats) -> Catalog.BoardStats:
  +mask = Prefix.pack_prefix(rows,0,word)
  Catalog.add_column(mask,Cells.column_count(mask),stats)

def summarize(+rows: Nat,words: +List<Word(rows)>,stats: Catalog.BoardStats) -> Catalog.BoardStats:
  match words:
    case Nil{}: stats
    case Con{word,tail}: summarize(rows,tail,add_word(rows,word,stats))

# Guarantees: decomposing a fixed-width board word returns exactly one complete word per column.
# Why it matters: complete-prefix folds start at the exact catalog width.
law codec_catalog_layout_length:
  for +rows: Nat
  for +columns: Nat
  for +word: Word(Nat.mul(columns,rows))
  {List.length(&2,Word(rows),layout(rows,columns,word)) == columns : Nat}

# Guarantees: concatenating the physical column words recovers the original top-first input bits.
# Why it matters: the residual cursor and catalog statistics can share a single board layout.
law codec_catalog_layout_flattens:
  for +rows: Nat
  for +columns: Nat
  for +word: Word(Nat.mul(columns,rows))
  {Columns.flatten(rows,layout(rows,columns,word)) == Columns.bits(Nat.mul(columns,rows),word) : +List<Bool>}

# Guarantees: accumulating complete top-first columns yields all statistics of the actual catalog's bottom-first reader.
# Why it matters: empty and full rows, holes and population can be compared without traversing the counted tree.
law codec_catalog_layout_measures:
  for +rows: Nat
  for +columns: Nat
  for +word: Word(Nat.mul(columns,rows))
  for +before: Nat
  for +acc: +List<Bool>
  {Catalog.measure(Catalog.columns(Nat.add(columns,before),rows,Codec.collect(Nat.mul(columns,rows),acc,word))) ==
    summarize(rows,layout(rows,columns,word),Catalog.measure(Catalog.columns(before,rows,acc))) : Catalog.BoardStats}
