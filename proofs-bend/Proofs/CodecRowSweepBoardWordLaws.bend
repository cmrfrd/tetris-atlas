import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRowSweepCompletedLaws.bend as Completed
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepRowPlaneLaws.bend as Plane
import ./CodecRowSweepWordsLaws.bend as Words

# 367. Joined replay geometry and the packed catalog word

def joined(+rows: Nat,+suffix: Nat,+done: +List<Word(rows)>,+word: Word(Nat.mul(1n+suffix,rows))) ->
  Grid.Grid(rows,Live.columns(rows,suffix,done)):
  +closed = List.length(&2,Word(rows),done)
  +pending = Words.to_grid(rows,1n+suffix,Words.decode(rows,1n+suffix,word))
  Plane.join_rows(rows,closed,1n+suffix,Grid.transpose(closed,rows,Completed.columns(rows,done)),pending)

# Guarantees: joining the replay's completed columns and pending grid gives exactly the decoded full catalog word.
# Why it matters: the row geometry is tested on the same physical cells that determine the retained board's ID.
law codec_row_sweep_joined_board_word:
  for +rows: Nat
  for +suffix: Nat
  for +done: +List<Word(rows)>
  for +word: Word(Nat.mul(1n+suffix,rows))
  -width = Live.columns(rows,suffix,done)
  -whole = Live.prepend_columns(rows,suffix,done,word)
  {joined(rows,suffix,done,word) == Words.to_grid(rows,width,Words.decode(rows,width,whole)) : Grid.Grid(rows,width)}

# Guarantees: the full packed word and the replay's joined grid give the same catalog statistics.
# Why it matters: the original row, hole and occupancy predicates apply to the exact replayed board.
law codec_row_sweep_joined_catalog_measure:
  for +rows: Nat
  for +suffix: Nat
  for +done: +List<Word(rows)>
  for +word: Word(Nat.mul(1n+suffix,rows))
  -width = Live.columns(rows,suffix,done)
  -whole = Live.prepend_columns(rows,suffix,done,word)
  -bits = Codec.collect(Nat.mul(width,rows),[],whole)
  {Catalog.measure(Catalog.columns(width,rows,bits)) ==
    Catalog.measure(Grid.from_rows(rows,width,joined(rows,suffix,done,word))) : Catalog.BoardStats}
