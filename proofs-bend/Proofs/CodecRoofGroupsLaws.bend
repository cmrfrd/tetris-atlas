import Base
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofUpper.bend as Upper

# 103. Counting all original bytes through roof choice groups

def byte_sum(~D: Data, ~score: @+context: D -> @+column: U32 -> @+byte: Upper.Byte -> Nat,
  +context: D, +column: U32, bytes: +List<Upper.Byte>) -> Nat:
  match bytes:
    case Nil{}: 0n
    case Con{head, rest}: Nat.add(score(context,column,head), byte_sum(~D,~score,context,column,rest))

def grouped(~D: Data, ~score: @+context: D -> @+column: U32 -> @+byte: Upper.Byte -> Nat,
  +context: D, groups: +List<Groups.Choice>) -> Nat:
  match groups:
    case Nil{}: 0n
    case Con{Groups.Choice{column,_,bytes}, rest}:
      Nat.add(byte_sum(~D,~score,context,column,bytes), grouped(~D,~score,context,rest))

def original(~D: Data, ~key: Upper.Byte -> U32, ~score: @+context: D -> @+column: U32 -> @+byte: Upper.Byte -> Nat,
  +context: D, bytes: +List<Upper.Byte>) -> Nat:
  match bytes:
    case Nil{}: 0n
    case Con{+head, rest}:
      Nat.add(score(context,key(head),head), original(~D,~key,~score,context,rest))

# Guarantees: grouping by column representative preserves any additive observation on the representative and its original byte.
# Why it matters: checking placement eligibility once per group preserves the contribution of every labeled choice, including its actual row bits and charges.
law codec_roof_groups_exact:
  for ~D: Data
  for ~key: Upper.Byte -> U32
  for ~score: @+context: D -> @+column: U32 -> @+byte: Upper.Byte -> Nat
  for +context: D
  for +bytes: +List<Upper.Byte>
  {grouped(~D,~score,context,Groups.choices(~key,bytes)) == original(~D,~key,~score,context,bytes) : Nat}

def Charged(groups: +List<Groups.Choice>) -> Type:
  match groups:
    case Nil{}: Unit
    case Con{Groups.Choice{column,count,bytes}, tail}:
      {count == List.length(&2,Upper.Byte,bytes) : Nat} & Charged(tail)

# Guarantees: each group stores exactly its number of original choices, so a rejected group can charge their fuel at once.
law codec_roof_groups_charged:
  for ~key: Upper.Byte -> U32
  for +bytes: +List<Upper.Byte>
  Charged(Groups.choices(~key,bytes))
