import Base
import ../Tetris/CodecPrefix.bend as Prefix
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecCapCarrierLaws.bend as Carrier
import ./CodecCapGeometryLaws.bend as Columns
import ./CodecRoofByteOrder.bend as ByteProof
import ./CodecRoofByteOrderLaws.bend as Byte
import ./CodecRoofColumnRankLaws.bend as Rank
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRangeWordOrderLaws.bend as Laws
import ./CodecRoofRangeWords.bend as RangeProof
import ./CodecRoofRangeWordsLaws.bend as Range
import ./CodecRoofWord.bend as WordProof
import ./CodecRoofWordLaws.bend as Physical

def placed_cut(column: Nat,+width: Nat,+bound: Word(8n),grid: Grid.Grid(width,20n)) ->
  {Range.admits(column,Byte.value(8n,bound),Upper.shifted_layout(12n,Grid.native_columns(width,20n,grid))) ==
    Laws.test(column,width,bound,Physical.to_columns(width,grid)) : Bool}:
  match column width grid:
    case _ 0n Unit{}: {==}
    case 0n 1n+k Grid.Line{+head,_}:
      +top = Byte.upper_word(head)
      +front = Grid.fit(8n,20n,Physical.flip(20n,head))
      Equal.trans(Bool,Nat.is_lt(Byte.upper_code(head),Byte.value(8n,bound)),
        Cmp.is_lt(Rank.compare(8n,top,bound)),Cmp.is_lt(Rank.compare(8n,front,bound)),
        Byte.codec_roof_byte_order_upper_cut(head,bound),
        Equal.cong(Word(8n),Bool,bits => Cmp.is_lt(Rank.compare(8n,bits,bound)),top,front,
          Equal.sym(Word(8n),front,top,Byte.codec_roof_byte_order_upper_prefix(head))))
    case 1n+j 1n+k Grid.Line{_,tail}: placed_cut(j,k,bound,tail)

def Laws.codec_roof_range_word_order(column,width,bound,grid):
  +columns = Physical.to_columns(width,grid)
  +native = Range.admits(column,Byte.value(8n,bound),Upper.shifted_layout(12n,Grid.native_columns(width,20n,grid)))
  +ordered = Columns.split_columns(width,Carrier.flatten(width,columns))
  %Equal.sym(Columns.Columns(width),ordered,columns,WordProof.split_flatten(width,columns)) :
    {native == Laws.test(column,width,bound,_) : Bool}
  placed_cut(column,width,bound,grid)

def fit_join(+take: Nat,+source: Nat,+left: Nat,+head: Word(source),+tail: Word(left),
  within: {Nat.is_le(take,source) == True{} : Bool}) ->
  {Grid.fit(take,Nat.add(source,left),Prefix.join(source,left,head,tail)) == Grid.fit(take,source,head) : Word(take)}:
  match take source head:
    case 0n _ _: {==}
    case 1n+k 0n WNil{}:
      Empty.absurd({Grid.fit(1n+k,left,tail) == Grid.fit(1n+k,0n,WNil{}) : Word(1n+k)},A.false_true(within))
    case 1n+k 1n+n WCon{+bit,+rest}:
      Equal.cong(Word(k),Word(1n+k),bits => WCon{bit,bits},
        Grid.fit(k,Nat.add(n,left),Prefix.join(n,left,rest,tail)),Grid.fit(k,n,rest),fit_join(k,n,left,rest,tail,within))

def Laws.codec_roof_range_word_head(left,head,tail):
  fit_join(8n,20n,left,head,tail,{==})
