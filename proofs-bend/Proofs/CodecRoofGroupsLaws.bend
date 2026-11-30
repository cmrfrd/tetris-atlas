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

# 128. Hole charges of grouped bytes

def cost(value: Upper.Byte) -> Nat:
  Upper.Byte{_,holes,_} = value
  holes

def Small(+limit: Nat,+byte: Upper.Byte) -> Data:
  {Nat.is_le(cost(byte),limit) == True{} : Bool}

def BytesFit(+limit: Nat,values: +List<Upper.Byte>) -> Data:
  match values:
    case Nil{}: Unit
    case Con{head,rest}: Sigma<&2,&2,Small(limit,head),_ => BytesFit(limit,rest)>

def GroupsFit(+limit: Nat,choices: +List<Groups.Choice>) -> Data:
  match choices:
    case Nil{}: Unit
    case Con{Groups.Choice{_,_,raws},rest}: Sigma<&2,&2,BytesFit(limit,raws),_ => GroupsFit(limit,rest)>

# Guarantees: grouping choices preserves a hole bound on every original byte.
# Why it matters: the weight shift charges each original byte while sharing the representative geometry check.
law codec_roof_groups_bound_holes:
  for ~key: Upper.Byte -> U32
  for +bytes: +List<Upper.Byte>
  for +limit: Nat
  for ready: BytesFit(limit,bytes)
  GroupsFit(limit,Groups.choices(~key,bytes))
