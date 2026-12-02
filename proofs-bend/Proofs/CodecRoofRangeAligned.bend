import Base
import ../Tetris/CodecPrefix.bend as Prefix
import ./CodecCapCarrier.bend as Carrier
import ./CodecCapGeometryLaws.bend as Columns
import ./CodecRoofColumnRankLaws.bend as Rank
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRangeAlignedLaws.bend as Laws
import ./CodecRoofRangeWordOrder.bend as OrderProof
import ./CodecRoofRangeWordOrderLaws.bend as Order
import ./CodecRoofWordInterval.bend as IntervalProof
import ./CodecRoofWordIntervalLaws.bend as Interval
import ./CodecWordPopulationLaws.bend as Words

def offset_length(route: Words.Route,+tail: +List<Bool>) ->
  {Laws.bits(route,List.length(&2,Bool,tail)) == List.length(&2,Bool,Interval.forward(route,tail)) : Nat}:
  match route:
    case Words.Root{}: {==}
    case Words.Branch{bit,parent}: offset_length(parent,Con{bit,tail})

def Laws.codec_roof_range_route_length(route):
  offset_length(route,[])

def pass_block(+length: Nat,+left: Nat,+offset: Nat,+bound: Word(8n),head: Word(length),+tail: Word(left)) ->
  {Laws.after(Nat.add(length,left),Nat.add(length,offset),bound,Prefix.join(length,left,head,tail)) ==
    Laws.after(left,offset,bound,tail) : Bool}:
  match length head:
    case 0n WNil{}: {==}
    case 1n+k WCon{_,rest}: pass_block(k,left,offset,bound,rest,tail)

def at_cut(+column: Nat,+width: Nat,+bound: Word(8n),cut: Columns.Cut<20n,Nat.mul(width,20n)>,
  next: @+word: Word(Nat.mul(width,20n)) ->
    {Order.admits(column,width,bound,word) == Laws.after(Nat.mul(width,20n),Nat.mul(column,20n),bound,word) : Bool}) ->
  {Order.test(1n+column,1n+width,bound,Columns.use_cut(Columns.Columns(1n+width),20n,Nat.mul(width,20n),cut,
      +head => +tail => Columns.ColumnCons{head,Columns.split_columns(width,tail)})) ==
    Laws.after(Nat.mul(1n+width,20n),Nat.mul(1n+column,20n),bound,Carrier.join_cut(20n,Nat.mul(width,20n),cut)) : Bool}:
  match cut:
    case Columns.Cut{+head,+tail}:
      +left = Nat.mul(width,20n)
      +offset = Nat.mul(column,20n)
      +at = Laws.after(left,offset,bound,tail)
      +under = Laws.after(Nat.add(20n,left),Nat.add(20n,offset),bound,Prefix.join(20n,left,head,tail))
      Equal.trans(Bool,Order.admits(column,width,bound,tail),at,under,next(tail),
        Equal.sym(Bool,under,at,pass_block(20n,left,offset,bound,head,tail)))

def at_head(+width: Nat,+bound: Word(8n),cut: Columns.Cut<20n,Nat.mul(width,20n)>) ->
  {Order.test(0n,1n+width,bound,Columns.use_cut(Columns.Columns(1n+width),20n,Nat.mul(width,20n),cut,
      +head => +tail => Columns.ColumnCons{head,Columns.split_columns(width,tail)})) ==
    Laws.after(Nat.mul(1n+width,20n),0n,bound,Carrier.join_cut(20n,Nat.mul(width,20n),cut)) : Bool}:
  match cut:
    case Columns.Cut{+head,+tail}:
      +left = Nat.mul(width,20n)
      +words = Prefix.join(20n,left,head,tail)
      +first = Grid.fit(8n,20n,head)
      +joined = Grid.fit(8n,Nat.add(20n,left),words)
      Equal.cong(Word(8n),Bool,bits => Cmp.is_lt(Rank.compare(8n,bits,bound)),first,joined,
        Equal.sym(Word(8n),joined,first,Order.codec_roof_range_word_head(left,head,tail)))

def joined_at(+column: Nat,+width: Nat,+bound: Word(8n),cut: Columns.Cut<20n,Nat.mul(width,20n)>,
  next: @+number: Nat -> @+word: Word(Nat.mul(width,20n)) ->
    {Order.admits(number,width,bound,word) == Laws.after(Nat.mul(width,20n),Nat.mul(number,20n),bound,word) : Bool}) ->
  {Order.test(column,1n+width,bound,Columns.use_cut(Columns.Columns(1n+width),20n,Nat.mul(width,20n),cut,
      +head => +tail => Columns.ColumnCons{head,Columns.split_columns(width,tail)})) ==
    Laws.after(Nat.mul(1n+width,20n),Nat.mul(column,20n),bound,Carrier.join_cut(20n,Nat.mul(width,20n),cut)) : Bool}:
  match column:
    case 0n: at_head(width,bound,cut)
    case 1n+k: at_cut(k,width,bound,cut,word => next(k,word))

def no_column(column: Nat,+bound: Word(8n)) ->
  {Order.admits(column,0n,bound,WNil{}) == True{} : Bool}:
  match column:
    case 0n: {==}
    case 1n+_: {==}

def encoded_at(width: Nat,+column: Nat,+bound: Word(8n),+word: Word(Nat.mul(width,20n))) ->
  {Order.admits(column,width,bound,word) ==
    Laws.after(Nat.mul(width,20n),Nat.mul(column,20n),bound,word) : Bool}:
  match width word:
    case 0n WNil{}: no_column(column,bound)
    case 1n++k _:
      +left = Nat.mul(k,20n)
      +cut = Columns.cut_word(20n,left,word)
      +stitched = Carrier.join_cut(20n,left,cut)
      +offset = Nat.mul(column,20n)
      +total = Nat.add(20n,left)
      Equal.trans(Bool,Order.admits(column,1n+k,bound,word),
        Laws.after(total,offset,bound,stitched),Laws.after(total,offset,bound,word),
        joined_at(column,k,bound,cut,+number => +tail => encoded_at(k,number,bound,tail)),
        Equal.cong(Word(total),Bool,full => Laws.after(total,offset,bound,full),stitched,word,Carrier.join_restores(20n,left,word)))

def Laws.codec_roof_range_encoded_at(column,width,bound,word):
  encoded_at(width,column,bound,word)

def after_fill(route: Words.Route,+left: Nat,+offset: Nat,+bound: Word(8n),+suffix: Word(left)) ->
  {Laws.after(Words.full_size(route,left),Laws.bits(route,offset),bound,Words.fill(route,left,suffix)) ==
    Laws.after(left,offset,bound,suffix) : Bool}:
  match route:
    case Words.Root{}: {==}
    case Words.Branch{bit,parent}: after_fill(parent,1n+left,1n+offset,bound,WCon{bit,suffix})

def Laws.codec_roof_range_route_aligned(route,left,offset,bound,suffix,aligned):
  +full = Words.full_size(route,8n+left)
  +word = Words.fill(route,8n+left,suffix)
  Equal.trans(Bool,Laws.after(full,offset,bound,word),Laws.after(full,Laws.bits(route,0n),bound,word),
    Laws.after(8n+left,0n,bound,suffix),
    Equal.cong(Nat,Bool,at => Laws.after(full,at,bound,word),offset,Laws.bits(route,0n),aligned),
    after_fill(route,8n+left,0n,bound,suffix))
