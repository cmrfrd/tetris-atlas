import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofNativePrefix.bend as Prefix
import ./CodecRoofPhysicalRowLaws.bend as Row
import ./CodecRoofWeightedPolynomialLaws.bend as Native

# 209. Consistency of native prefix masks

def disjoint(fixed: Count.Fixed) -> Data:
  Count.Fixed{ones,zeros} = fixed
  {U32.and(ones,zeros) == 0 : U32}

def fixed(masked: Upper.Masked) -> Count.Fixed:
  Upper.Masked{mask,_} = masked
  mask

# Guarantees: capturing a top-first prefix never forces the same cell both occupied and vacant.
# Why it matters: the lower and upper counters can use the same native masks without a consistency assumption.
law codec_roof_prefix_column_disjoint:
  for +rows: Nat
  for +prefix: +List<Bool>
  disjoint(fixed(Upper.take(rows,prefix)))

# Guarantees: every window of the native prefix masks passes the cache builder's conflict check.
# Why it matters: a real prefix cannot make a valid codec configuration fail the lower cache check.
law codec_roof_prefix_cache_mask_consistent:
  for +width: Nat
  for +prefix: +List<Bool>
  for +window: U32
  {Band.consistent(window,Upper.masks(width,prefix)) == True{} : Bool}

# Guarantees: the lower row constraints projected from a native prefix are consistent for every playable row.
# Why it matters: the exact physical lower-row coefficient and assembly proofs apply directly to actual prefix masks.
law codec_roof_prefix_valid_physical_rows:
  for +width: Nat
  for +prefix: +List<Bool>
  for +rows: Nat
  for +within: {Nat.is_le(rows,32n) == True{} : Bool}
  Row.ValidRows(rows,Upper.masks(width,prefix))

def key(cap: Nat) -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap}

def allowance(+depth: Nat,bins_per_slot: Nat) -> Nat:
  U32.to_nat(U32.shln(U32.from_nat(bins_per_slot),depth))

# Guarantees: every supported 10×20 merge uses the prepared lower table for the native prefix and preserves the real scheduler and join receipt.
# Why it matters: the checked assembly laws can target the production merge directly without assuming its cache builder succeeds.
law codec_roof_supported_prefix_uses_prepared_cache:
  for +prefix: +List<Bool>
  for +depth: Nat
  for +bins_per_slot: Nat
  for +cap: Nat
  for +fuel: Nat
  {Merge.supported(key(cap),prefix,depth,bins_per_slot,fuel,True{}) ==
    Merge.join_count(Prefix.spectrum(prefix,depth,allowance(depth,bins_per_slot),cap,fuel),
      Native.prepared(12n,10n,cap,Upper.masks(10n,prefix)),fuel) : Merge.Report}

def admissible(prefix: +List<Bool>,+depth: Nat,+bins_per_slot: Nat) -> Bool:
  +depth_ok = Bool.and(Nat.is_le(1n,depth),Nat.is_le(depth,20n))
  +bins_ok = Bool.and(Nat.is_le(1n,bins_per_slot),Nat.is_le(bins_per_slot,8n))
  Bool.and(Nat.is_le(List.length(&2,Bool,prefix),200n),Bool.and(depth_ok,bins_ok))

# Guarantees: the actual height-20 merge with valid limits reports exactly the lower assembly weights admitted by the joint budget for the emitted spectrum, or defers with the scheduler counters.
# Why it matters: the 12×10 lower band is fully connected to the production call without requiring facts about the prefix masks or proof of its table dimensions.
law codec_roof_prefix_merge_assembly_receipt:
  for ~mass: Digits.Number -> Nat
  for ~add: Scatter.Additive(~mass,~Digits.add)
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for ~deposit: Sum.Deposit(~mass)
  for ~combine: Sum.Combine(~mass)
  for +prefix: +List<Bool>
  for +depth: Nat
  for +bins_per_slot: Nat
  for +cap: Nat
  for +fuel: Nat
  for allowed: {admissible(prefix,depth,bins_per_slot) == True{} : Bool}
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for +one: {mass(Digits.single(1n)) == 1n : Nat}
  Budget.Receipt(~mass,Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),Native.area(12n,10n),cap,Native.modulus(10n),fuel,
    Prefix.spectrum(prefix,depth,allowance(depth,bins_per_slot),cap,fuel),
    Merge.count_limited(key(cap),prefix,depth,bins_per_slot,fuel))
