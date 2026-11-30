import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRowSweep.bend as Sweep
import ./BoardCodecLaws.bend as Table
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofDenseSelectLaws.bend as Select
import ./CodecWideSelectLaws.bend as Wide

# 109. Public digit budget for a dense roof rank

def Valid(+base: Nat, +fuel: Nat, value: Dense.Outcome<Digits.Number>) -> Data:
  match value:
    case Dense.Found{id}: Sub.Valid(base,fuel,id)
    case _: Unit

# Guarantees: a canonical number within a canonical upper bound fits that bound's shorter digit budget.
# Why it matters: a loose intermediate arithmetic bound can be tightened using the final numeric rank.
law codec_digits_budget_by_value:
  for +quota: Nat
  for +wanted: Nat
  for +extra: Nat
  for +chosen: Digits.Number
  for +bound: Digits.Number
  for +chosen_ok: Sub.Valid(1n+quota,Nat.add(extra,wanted),chosen)
  for +bound_ok: Sub.Valid(1n+quota,wanted,bound)
  for below: {Nat.is_le(Values.value(1n+quota,chosen),Values.value(1n+quota,bound)) == True{} : Bool}
  Sub.Valid(1n+quota,wanted,chosen)

# Guarantees: the native ranking walk has canonical digits under a budget that grows with the number of remaining bits.
# Why it matters: the encoder can add branch offsets without assuming its final public size.
law codec_roof_rank_wide_budget:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +n: Nat
  for +extra: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +cursor: Dense.Cursor
  for +table: Codec.Table<n>
  for +word: Word(n)
  for +offset: Digits.Number
  for +enough: {Nat.is_le(1n,quota) == True{} : Bool}
  for +offset_ok: Sub.Valid(1n+quota,11n+extra,offset)
  for ready: Select.Ready(~count,~weight,1n+quota,key,fuel,n,cursor,table)
  Valid(1n+quota,1n+Nat.add(Nat.add(n,11n),extra),Dense.rank_at(~count,~weight,1n+quota,n,key,fuel,cursor,word,offset))

# Guarantees: when the reference intervals and the root capacity are exact, every successful native encode fits the decoder's eleven-digit guard.
# Why it matters: a correct numeric rank must also be accepted by the public decoder representation.
law codec_roof_encoder_public_budget:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +n: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +cursor: Dense.Cursor
  for +table: Codec.Table<n>
  for +word: Word(n)
  for enough: {Nat.is_le(1n,quota) == True{} : Bool}
  for +ready: Select.Ready(~count,~weight,1n+quota,key,fuel,n,cursor,table)
  for counted: Table.Counted(n,table)
  for exact: Wide.Weight(1n+quota,11n,Dense.capacity_at(1n+quota,n,Dense.Plan{key,fuel,cursor}),Codec.count(n,table))
  Valid(1n+quota,11n,Dense.encode_with_at(~count,~weight,1n+quota,n,Dense.Plan{key,fuel,cursor},word))

# Guarantees: every board that the native encoder admits comes back unchanged through the public decoder.
# Why it matters: a rank in the dense reference interval also passes the native size and digit checks.
law codec_roof_round_trip_word:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +n: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +cursor: Dense.Cursor
  for +table: Codec.Table<n>
  for +word: Word(n)
  for +id: Digits.Number
  for enough: {Nat.is_le(1n,quota) == True{} : Bool}
  for +ready: Select.Ready(~count,~weight,1n+quota,key,fuel,n,cursor,table)
  for +counted: Table.Counted(n,table)
  for +exact: Wide.Weight(1n+quota,11n,Dense.capacity_at(1n+quota,n,Dense.Plan{key,fuel,cursor}),Codec.count(n,table))
  for +encoded: {Dense.encode_with_at(~count,~weight,1n+quota,n,Dense.Plan{key,fuel,cursor},word) ==
    Dense.Found{id} : Dense.Outcome<Digits.Number>}
  {Dense.decode_with_at(~count,~weight,1n+quota,n,Dense.Plan{key,fuel,cursor},id) ==
    Dense.Found{word} : Dense.Outcome<Word(n)>}

# Guarantees: every canonical ID that the native decoder admits re-encodes to the same canonical digits.
# Why it matters: the decoder and encoder agree on the meaning of every admitted ID in the retained reference interval.
law codec_roof_round_trip_id:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +n: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +cursor: Dense.Cursor
  for +table: Codec.Table<n>
  for +word: Word(n)
  for enough: {Nat.is_le(1n,quota) == True{} : Bool}
  for +id: Digits.Number
  for +ready: Select.Ready(~count,~weight,1n+quota,key,fuel,n,cursor,table)
  for +counted: Table.Counted(n,table)
  for +exact: Wide.Weight(1n+quota,11n,Dense.capacity_at(1n+quota,n,Dense.Plan{key,fuel,cursor}),Codec.count(n,table))
  for +id_ok: Sub.Valid(1n+quota,11n,id)
  for decoded: {Dense.decode_with_at(~count,~weight,1n+quota,n,Dense.Plan{key,fuel,cursor},id) ==
    Dense.Found{word} : Dense.Outcome<Word(n)>}
  {Dense.encode_with_at(~count,~weight,1n+quota,n,Dense.Plan{key,fuel,cursor},word) ==
    Dense.Found{id} : Dense.Outcome<Digits.Number>}
