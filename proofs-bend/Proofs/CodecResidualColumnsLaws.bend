import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecPrefixChargeLaws.bend as Prefix

# 306. Streaming completed and partial column observations

def finish(close: Bool,common: U32,occupied: U32,+packed: U32) -> Prefix.PackedColumns:
  match close:
    case False{}: Prefix.PackedColumns{common,occupied,packed}
    case True{}: Prefix.PackedColumns{U32.and(common,packed),U32.or(occupied,packed),0}

def Reading(+expected: Prefix.PackedColumns,found: Maybe<&2,Prefix.PackedColumns>) -> Data:
  match found:
    case None{}: Unit
    case Some{columns}: {columns == expected : Prefix.PackedColumns}

def Seen(+expected: Prefix.PackedColumns,state: Residual.State) -> Data:
  Reading(expected,Prefix.packed_reading(state))

def bits(+n: Nat,word: Word(n)) -> +List<Bool>:
  match n word:
    case 0n WNil{}: []
    case 1n++k WCon{bit,tail}: Con{bit,bits(k,tail)}

def fields(cursor: Sweep.Cursor) -> Residual.State:
  Sweep.Cursor{_,state} = cursor
  state

def column_portion(+n: Nat,+unread: Nat,+columns: Prefix.PackedColumns,word: Word(n)) -> Prefix.PackedColumns:
  match n columns:
    case 0n _: columns
    case 1n+k Prefix.PackedColumns{common,occupied,current}:
      finish(Nat.is_eq(unread,0n),common,occupied,Prefix.pack_prefix(1n+k,current,word))

# Guarantees: a fitting slice of a column packs exactly its supplied cells at every live endpoint. The final cell folds the column into the row masks.
# Why it matters: the row sweep can recover completed-column masks and the unfinished column from a chronological prefix.
law codec_residual_column_portion:
  for +n: Nat
  for +quota: Nat
  for +modulus: U32
  for +suffix: Nat
  for +unread: Nat
  for +word: Word(n)
  for +columns: Prefix.PackedColumns
  for +state: Residual.State
  for +fits: {Nat.is_le(Nat.add(n,unread),1n+quota) == True{} : Bool}
  for seen: Seen(columns,state)
  Seen(column_portion(n,unread,columns,word),
    fields(Dense.restrict(Nat.add(n,Nat.add(unread,Nat.mul(suffix,1n+quota))),
      Sweep.Cursor{Residual.Rules{1n+quota,modulus},state},bits(n,word))))

def flatten(+height: Nat,words: +List<Word(height)>) -> +List<Bool>:
  match words:
    case Nil{}: []
    case Con{word,tail}: List.append(&2,Bool,bits(height,word),flatten(height,tail))

def masks(+height: Nat,words: +List<Word(height)>,common: U32,occupied: U32) -> Prefix.PackedColumns:
  match words:
    case Nil{}: Prefix.PackedColumns{common,occupied,0}
    case Con{+word,tail}:
      +packed = Prefix.pack_prefix(height,0,word)
      masks(height,tail,U32.and(common,packed),U32.or(occupied,packed))

# Guarantees: a live restriction over whole columns has their exact intersection and union masks, with the next column empty.
# Why it matters: rank and select can reason about a whole completed prefix using physical column words.
law codec_residual_whole_columns:
  for +quota: Nat
  for +words: +List<Word(1n+quota)>
  for +left: Nat
  for +modulus: U32
  for +state: Residual.State
  for +common: U32
  for +occupied: U32
  for seen: Seen(Prefix.PackedColumns{common,occupied,0},state)
  Seen(masks(1n+quota,words,common,occupied),
    fields(Dense.restrict(Nat.mul(Nat.add(List.length(&2,Word(1n+quota),words),left),1n+quota),
      Sweep.Cursor{Residual.Rules{1n+quota,modulus},state},flatten(1n+quota,words))))

# 307. Native geometry of a bit-list prefix

type Cut<-height: Nat> is Data:
  Complete{word: Word(height), tail: +List<Bool>}
  Partial{read: Nat, open: Nat, word: Word(read), span: {Nat.add(read,1n+open) == height : Nat}}

def prepend(+n: Nat,+bit: Bool,cut: Cut<n>) -> Cut<1n+n>:
  match cut:
    case Complete{word,tail}: Complete{WCon{bit,word},tail}
    case Partial{+read,+open,word,span}:
      Partial{1n+read,open,WCon{bit,word},Equal.cong(Nat,Nat,next => 1n+next,Nat.add(read,1n+open),n,span)}

def take(+n: Nat, bits: +List<Bool>) -> Cut<n>:
  match n bits:
    case 0n rest: Complete{WNil{},rest}
    case 1n+k Nil{}: Partial{0n,k,WNil{},{==}}
    case 1n+k Con{bit,rest}: prepend(k,bit,take(k,rest))

def restore(+n: Nat,cut: Cut<n>) -> +List<Bool>:
  match cut:
    case Complete{word,tail}: List.append(&2,Bool,bits(n,word),tail)
    case Partial{+read,_,word,_}: bits(read,word)

def observe_cut(+height: Nat,cut: Cut<height>,common: U32,occupied: U32,
  next: @+bits: +List<Bool> -> U32 -> U32 -> Prefix.PackedColumns) -> Prefix.PackedColumns:
  match cut:
    case Complete{word,tail}:
      +packed = Prefix.pack_prefix(height,0,word)
      next(tail,U32.and(common,packed),U32.or(occupied,packed))
    case Partial{+read,_,word,_}: Prefix.PackedColumns{common,occupied,Prefix.pack_prefix(read,0,word)}

def observe(+columns: Nat,+height: Nat, +bits: +List<Bool>,common: U32,occupied: U32) -> Prefix.PackedColumns:
  match columns:
    case 0n: Prefix.PackedColumns{common,occupied,0}
    case 1n+left:
      observe_cut(height,take(height,bits),common,occupied,
        more => mask => filled => observe(left,height,more,mask,filled))

def seed(+height: Nat) -> U32:
  U32.sub(U32.shln(1,height),1)

# Guarantees: the native cursor on a positive-height catalog key has the independently packed geometry for every bit-list prefix that leaves it live.
# Why it matters: the reference column masks and partial word follow from the actual input list without an assumed column decomposition.
law codec_residual_catalog_prefix_geometry:
  for +columns: Nat
  for +quota: Nat
  for +playable: Nat
  for +holes: Nat
  for +prefix: +List<Bool>
  Seen(observe(columns,1n+quota,prefix,seed(1n+quota),0),
    fields(Dense.restrict(Catalog.width(Catalog.CodecKey{Catalog.Dimensions{columns,playable},1n+quota,holes}),
      Sweep.Cursor{Residual.rules(Catalog.CodecKey{Catalog.Dimensions{columns,playable},1n+quota,holes}),
                   Residual.initial(Catalog.CodecKey{Catalog.Dimensions{columns,playable},1n+quota,holes})},prefix)))

# Guarantees: packing a top-first word onto an existing mask equals the catalog's bottom-first mask of the same cells.
# Why it matters: prefix geometry and the structural reference can share the same physical column word.
law codec_residual_catalog_word_mask:
  for +n: Nat
  for +stored: Nat
  for +before: +List<Bool>
  for +word: Word(n)
  {Catalog.mask(Nat.add(n,stored),Codec.collect(n,before,word)) ==
    Prefix.pack_prefix(n,Catalog.mask(stored,before),word) : U32}

# Guarantees: splitting a flattened sequence of complete column words recovers their mask fold.
# Why it matters: physical word layouts can be substituted for bit-list prefixes without another native replay.
law codec_residual_flattened_masks:
  for +height: Nat
  for +words: +List<Word(height)>
  for +common: U32
  for +occupied: U32
  {observe(List.length(&2,Word(height),words),height,flatten(height,words),common,occupied) ==
    masks(height,words,common,occupied) : Prefix.PackedColumns}
