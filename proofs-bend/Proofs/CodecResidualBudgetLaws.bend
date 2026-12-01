import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/Game.bend as Game
import ./CodecPrefixChargeLaws.bend as Prefix
import ./CodecResidualColumnsLaws.bend as Columns

# 308. Native hole-budget replay

def spend(charge: Nat,budget: Maybe<&2,Nat>) -> Maybe<&2,Nat>:
  match budget:
    case None{}: None{}
    case Some{left}: Prefix.pay(charge,left)

def budget(cursor: Sweep.Cursor) -> Maybe<&2,Nat>:
  Prefix.budget_reading(Columns.fields(cursor))

# Guarantees: a fitting column slice spends exactly the reference hole debit, and the native cursor rejects precisely when it cannot pay.
# Why it matters: grouped row counts can use the native remaining budget as the physical total budget minus the supplied prefix's holes.
law codec_residual_column_budget:
  for +n: Nat
  for +quota: Nat
  for +modulus: U32
  for +suffix: Nat
  for +unread: Nat
  for +word: Word(n)
  for +common: U32
  for +occupied: U32
  for +current: U32
  for +state: Residual.State
  for +fits: {Nat.is_le(Nat.add(n,unread),1n+quota) == True{} : Bool}
  for +space: {Nat.is_le(Nat.add(Game.height(current),n),32n) == True{} : Bool}
  for +seen: Columns.Seen(Prefix.PackedColumns{common,occupied,current},state)
  {budget(Dense.restrict(Nat.add(n,Nat.add(unread,Nat.mul(suffix,1n+quota))),
    Sweep.Cursor{Residual.Rules{1n+quota,modulus},state},Columns.bits(n,word))) ==
    spend(Prefix.prefix_debit(n,U32.is_ne(current,0),word),Prefix.budget_reading(state)) : Maybe<&2,Nat>}

def sliced_holes(+height: Nat,cut: Columns.Cut<height>,next: @+tail: +List<Bool> -> Nat) -> Nat:
  match cut:
    case Columns.Complete{word,tail}: Nat.add(Prefix.prefix_debit(height,False{},word),next(tail))
    case Columns.Partial{+read,_,word,_}: Prefix.prefix_debit(read,False{},word)

def prefix_holes(+columns: Nat,+height: Nat,+bits: +List<Bool>) -> Nat:
  match columns:
    case 0n: 0n
    case 1n+left: sliced_holes(height,Columns.take(height,bits),tail => prefix_holes(left,height,tail))

# Guarantees: the initial catalog cursor spends the summed physical hole debits of the actual input prefix, or rejects when they exceed its budget.
# Why it matters: the remaining budget used by the row sweep is exact for complete columns and the unfinished column, with the same board-edge cutoff as the decoder.
law codec_residual_catalog_prefix_budget:
  for +columns: Nat
  for +quota: Nat
  for +playable: Nat
  for +holes: Nat
  for +prefix: +List<Bool>
  for room: {Nat.is_le(1n+quota,32n) == True{} : Bool}
  {budget(Dense.restrict(Catalog.width(Catalog.CodecKey{Catalog.Dimensions{columns,playable},1n+quota,holes}),
    Sweep.Cursor{Residual.rules(Catalog.CodecKey{Catalog.Dimensions{columns,playable},1n+quota,holes}),
                 Residual.initial(Catalog.CodecKey{Catalog.Dimensions{columns,playable},1n+quota,holes})},prefix)) ==
    spend(prefix_holes(columns,1n+quota,prefix),Prefix.budget_reading(Residual.initial(
      Catalog.CodecKey{Catalog.Dimensions{columns,playable},1n+quota,holes}))) : Maybe<&2,Nat>}
