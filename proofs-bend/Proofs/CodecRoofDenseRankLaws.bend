import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofDenseSelectLaws.bend as Select

# 107. Numeric rank in wide retained intervals

def value(+base: Nat, rank: Dense.Outcome<Digits.Number>) -> Dense.Outcome<Nat>:
  match rank:
    case Dense.Found{id}: Dense.Found{Values.value(base,id)}
    case Dense.Missing{}: Dense.Missing{}
    case Dense.Deferred{}: Dense.Deferred{}
    case Dense.Unsupported{}: Dense.Unsupported{}

# Guarantees: the native rank returns the reference rank plus the given offset, or rejects the same word.
# Why it matters: each one bit adds exactly the retained zero-child weight, without conflating an incomplete counter with a rejected board.
law codec_roof_dense_rank_at_exact:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +n: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +cursor: Dense.Cursor
  for +table: Codec.Table<n>
  for +word: Word(n)
  for +offset: Digits.Number
  for ready: Select.Ready(~count,~weight,1n+quota,key,fuel,n,cursor,table)
  {value(1n+quota,Dense.rank_at(~count,~weight,1n+quota,n,key,fuel,cursor,word,offset)) ==
    Dense.lift(Nat,Codec.offset(Values.value(1n+quota,offset),Codec.rank(n,table,word))) : Dense.Outcome<Nat>}

# Guarantees: the public encoder produces exactly the reference's numeric rank for each retained word when the prefix intervals and leaves agree.
# Why it matters: the same evidence that verifies decoding gives the dense numeric ID assignment for encoding.
law codec_roof_dense_encode_exact:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +n: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +cursor: Dense.Cursor
  for +table: Codec.Table<n>
  for +word: Word(n)
  for ready: Select.Ready(~count,~weight,1n+quota,key,fuel,n,cursor,table)
  {value(1n+quota,Dense.encode_with_at(~count,~weight,1n+quota,n,Dense.Plan{key,fuel,cursor},word)) ==
    Dense.lift(Nat,Codec.rank(n,table,word)) : Dense.Outcome<Nat>}
