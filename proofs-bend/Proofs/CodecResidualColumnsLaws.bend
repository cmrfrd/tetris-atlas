import Base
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
