import Base
import ./CodecFiniteSumLaws.bend as Finite

# 333. One selection in a rectangular list of row quotas

type Quota is Data:
  Quota{dropped: Nat,opened: Nat}

type Target is Data:
  Target{dropped: Nat,opened: Nat,value: Nat}

def open_range(left: Nat,+first: Nat,+dropped: Nat) -> +List<Quota>:
  match left:
    case 0n: [Quota{dropped,first}]
    case 1n+k: Con{Quota{dropped,first},open_range(k,1n+first,dropped)}

def rectangle(left: Nat,+first: Nat,+max_open: Nat) -> +List<Quota>:
  match left:
    case 0n: open_range(max_open,0n,first)
    case 1n+k: List.append(&2,Quota,open_range(max_open,0n,first),rectangle(k,1n+first,max_open))

def select(target: Target,quota: Quota) -> Nat:
  Target{dropped,opened,value} = target
  Quota{d,o} = quota
  Bool.pick(Nat,Bool.and(Nat.is_eq(d,dropped),Nat.is_eq(o,opened)),value,0n)

# Guarantees: a rectangular dropped-and-opened range contains each in-range target pair once.
# Why it matters: summing candidate groups per physical word keeps its entire weight exactly when its unique quotas fit.
law codec_row_sweep_quota_grid_select:
  for +max_drop: Nat
  for +max_open: Nat
  for +dropped: Nat
  for +opened: Nat
  for +value: Nat
  {Finite.sum(~Quota,~Target,~select,rectangle(max_drop,0n,max_open),Target{dropped,opened,value}) ==
    Bool.pick(Nat,Bool.and(Nat.is_le(dropped,max_drop),Nat.is_le(opened,max_open)),value,0n) : Nat}
