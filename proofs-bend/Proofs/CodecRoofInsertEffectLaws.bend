import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofSpanInsertLaws.bend as Insert

# 129. Exact edit made by the native roof hash insertion

# Guarantees: a successful merge comparison makes the geometry keys equal.
# Why it matters: hash collisions alone cannot authorize a join, and the key preserves the geometry and row observations used by later stages.
law codec_roof_merge_same_sound:
  for +left: Merge.Key
  for +right: Merge.Key
  for +yes: {Merge.same(left, right) == True{} : Bool}
  {left == right : Merge.Key}

def may_write(+key: Merge.Key, prior: Merge.Slot) -> Bool:
  match prior:
    case Merge.Open{}: True{}
    case Merge.Used{stored,_,_}: Merge.same(key,stored)

def new_slot(~join: Merge.CoefficientJoin(),+key: Merge.Key,+weights: +List<Weights.Bin>,prior: Merge.Slot) -> Merge.Slot:
  match prior:
    case Merge.Open{}: Merge.Used{key,weights,List.length(&2,Weights.Bin,weights)}
    case Merge.Used{_,old,_}:
      +joined = join(old,weights)
      Merge.Used{key,joined,List.length(&2,Weights.Bin,joined)}

def ReadAt(-source: Array<Merge.Slot>,+at: U32,+prior: Merge.Slot) -> Data:
  {Array.get(Merge.Slot,source,at) == (source,prior) : Array<Merge.Slot> & Merge.Slot}

def Effect(~join: Merge.CoefficientJoin(),-source: Array<Merge.Slot>,+depth: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,
  result: Maybe<&1,Merge.Layer>) -> Type:
  match result:
    case None{}: Unit
    case Some{Merge.Layer{table,_,_}}:
      Sigma<&1,&1,U32,at =>
        Sigma<&1,&1,Merge.Slot,prior => Insert.Fits(depth,at) & ReadAt(source,at,prior) &
          {may_write(key,prior) == True{} : Bool} &
          {table == Array.set(Merge.Slot,source,at,new_slot(~join,key,weights,prior)) : Array<Merge.Slot>}>>

# Guarantees: a successful insertion writes exactly one in-range address, open or matching the incoming key.
# Why it matters: invariants can use the exact prior slot and replacement, including when probing collides.
law codec_roof_insert_effect:
  for ~join: Merge.CoefficientJoin()
  for left: Nat
  for +depth: Nat
  for +bin_limit: Nat
  for +at: U32
  for table: Array<Merge.Slot>
  for +sizes: Merge.Sizes
  for +span: Merge.Span
  for +key: Merge.Key
  for +weights: +List<Weights.Bin>
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for inside: Insert.Fits(depth,at)
  Effect(~join,table,depth,key,weights,
    Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bin_limit),key,weights,Merge.Layer{table,sizes,span}))
