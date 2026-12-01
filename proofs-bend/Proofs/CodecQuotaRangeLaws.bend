import Base
import ./CodecFiniteSumLaws.bend as Finite

# 332. Exact selection in an inclusive quota range

def inclusive(left: Nat,+first: Nat) -> +List<Nat>:
  match left:
    case 0n: [first]
    case 1n+k: Con{first,inclusive(k,1n+first)}

type Target is Data:
  Target{index: Nat,value: Nat}

def select(target: Target,at: Nat) -> Nat:
  Target{index,value} = target
  Bool.pick(Nat,Nat.is_eq(at,index),value,0n)

# Guarantees: selecting an offset in a consecutive inclusive range contributes its weight exactly once if in range, otherwise zero.
# Why it matters: exact dropped and opened counts choose one group in the rectangular scan.
law codec_quota_range_select:
  for +left: Nat
  for +first: Nat
  for +offset: Nat
  for +value: Nat
  {Finite.sum(~Nat,~Target,~select,inclusive(left,first),Target{Nat.add(first,offset),value}) ==
    Bool.pick(Nat,Nat.is_le(offset,left),value,0n) : Nat}
