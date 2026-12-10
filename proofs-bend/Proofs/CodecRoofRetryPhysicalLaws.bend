import Base
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofRetry.bend as Native
import ./CodecRoofCorrectionLaws.bend as Receipt
import ./CodecRoofRetryLaws.bend as Retry
import ./CodecRoofSubtreeLaws.bend as Subtree
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecWordPopulationLaws.bend as Words
import ./CodecRoofStructuralCapacityLaws.bend as Population

# 290. Physical roof counts through bounded retries

def mass(cap: Nat,prefix: +List<Bool>) -> Nat:
  Subtree.physical(Route.grow(prefix,Words.Root{}),cap)

# Guarantees: the route-indexed retry count measures exactly the physical boards matching the supplied prefix.
# Why it matters: normalization of the route is separate from the count and native retry logic.
law codec_roof_retry_routed_cardinality:
  for +cap: Nat
  for +prefix: +List<Bool>
  {mass(cap,prefix) == Population.cardinality(Population.Query{prefix,cap}) : Nat}

# Guarantees: the retry's appended bits partition the physical pool and its total fits the digit budget.
# Why it matters: individual exact backend receipts suffice to assemble the recursive retry evidence.
law codec_roof_retry_physical_partition:
  for +base: Nat
  for +cap: Nat
  for +prefix: +List<Bool>
  for +remaining: Nat
  for at: Retry.AtWidth(200n,prefix,1n+remaining)
  for capacity: {Nat.is_le(1n+Nat.pow(2n,200n),Nat.pow(base,11n)) == True{} : Bool}
  {mass(cap,prefix) == Nat.add(mass(cap,Retry.child(prefix,False{})),mass(cap,Retry.child(prefix,True{}))) : Nat} &
  {Nat.is_le(1n+mass(cap,prefix),Nat.pow(base,11n)) == True{} : Bool}

# Guarantees: on the full-height key, sound backend receipts imply sound bounded retry receipts for arbitrary supported bit prefixes.
# Why it matters: the exact physical split and the eleven-limb budget are discharged from the board model.
law codec_roof_retry_physical:
  for ~count: Dense.Counter()
  for ~quota: Nat
  for ~cap: Nat
  for ~fuel: Nat
  for ~source: Retry.Source(~count,~(bits => mass(cap,bits)),1n+quota,Population.key(cap),fuel)
  for ~capacity: {Nat.is_le(1n+Nat.pow(2n,200n),Nat.pow(1n+quota,11n)) == True{} : Bool}
  for +depth: Nat
  for +prefix: +List<Bool>
  for +remaining: Nat
  for at: Retry.AtWidth(200n,prefix,remaining)
  for enough: {Nat.is_le(1n,quota) == True{} : Bool}
  Receipt.Sound(1n+quota,mass(cap,prefix),Native.run_at(~count,1n+quota,depth,Population.key(cap),prefix,fuel))
