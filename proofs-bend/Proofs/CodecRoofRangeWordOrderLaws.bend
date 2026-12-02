import Base
import ../Tetris/CodecPrefix.bend as Prefix
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecCapGeometryLaws.bend as Columns
import ./CodecRoofByteOrderLaws.bend as Byte
import ./CodecRoofColumnRankLaws.bend as Rank
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRangeWordsLaws.bend as Range
import ./CodecRoofWordLaws.bend as Physical

# 451. Native roof-column cutoffs in codec word order

def test(column: Nat,+width: Nat,+bound: Word(8n),columns: Columns.Columns(width)) -> Bool:
  match column width columns:
    case _ 0n Unit{}: True{}
    case 0n 1n+k Columns.ColumnCons{head,_}:
      Cmp.is_lt(Rank.compare(8n,Grid.fit(8n,20n,head),bound))
    case 1n+j 1n+k Columns.ColumnCons{_,tail}: test(j,k,bound,tail)

def admits(+column: Nat,+width: Nat,+bound: Word(8n),word: Word(Nat.mul(width,20n))) -> Bool:
  test(column,width,bound,Columns.split_columns(width,word))

# Guarantees: the selected native upper byte passes precisely when the corresponding column of the encoded board is earlier in top-first order.
# Why it matters: the range relation uses the same board order as the dense ID codec, including cutoffs in later columns.
law codec_roof_range_word_order:
  for +column: Nat
  for +width: Nat
  for +bound: Word(8n)
  for +grid: Grid.Grid(width,20n)
  {Range.admits(column,Byte.value(8n,bound),Upper.shifted_layout(12n,Grid.native_columns(width,20n,grid))) ==
    admits(column,width,bound,Physical.encode(width,grid)) : Bool}

# Guarantees: when a suffix starts with a complete column, its first eight bits are exactly that column's first eight bits.
# Why it matters: the first eight branches of rank can be replaced by the strict byte count after the earlier columns are fixed.
law codec_roof_range_word_head:
  for +left: Nat
  for +head: Word(20n)
  for +tail: Word(left)
  {Grid.fit(8n,Nat.add(20n,left),Prefix.join(20n,left,head,tail)) == Grid.fit(8n,20n,head) : Word(8n)}
