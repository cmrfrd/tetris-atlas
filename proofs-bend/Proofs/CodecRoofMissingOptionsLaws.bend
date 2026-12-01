import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofMerge.bend as Merge
import ./CodecRoofGridPopulationLaws.bend as Population
import ./CodecRoofLayoutWeightLaws.bend as Layouts
import ./CodecRoofUpperWordsLaws.bend as Words

# 252. Prefix dispatch and empty upper options

def allowed(prefix: +List<Bool>) -> Bool:
  List.all(&2,+List<Upper.Byte>,Upper.nonempty,Upper.columns(Upper.masks(10n,prefix)))

# Guarantees: an empty column option set prevents a qualifying upper layout at every label.
# Why it matters: the shortcut rules out the entire upper band without a histogram or work budget.
law codec_roof_missing_option_layouts:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +holes: Nat
  for +odd: Bool
  for absent: {allowed(prefix) == False{} : Bool}
  {Layouts.layouts(prefix,cap,holes,odd) == [] : +List<Words.Layout()>}

# Guarantees: there are no physical boards in the exclusion population when any compiled column lacks an option.
# Why it matters: a zero upper choice makes every complete-board label product empty.
law codec_roof_missing_option_population:
  for +prefix: +List<Bool>
  for +cap: Nat
  for absent: {allowed(prefix) == False{} : Bool}
  {Population.population(prefix,12n,cap) == [] : +List<Population.FullGrid(12n,10n)>}

# Guarantees: every supported query at the public entry point reaches the adaptive dispatcher with the actual column gate and both workload limits.
# Why it matters: the checked direct, merged and row-corrected branch contracts apply to the same public query.
law codec_roof_adaptive_dispatch:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +fuel: Nat
  for inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}
  {Bound.exact(Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},prefix,fuel) ==
    Bound.query_exact(Digits.lower_quota(),Digits.upper_quota(),allowed(prefix),
      Upper.within(Upper.columns(Upper.masks(10n,prefix)),Nat.min(fuel,1024n)),
      Upper.within(Upper.columns(Upper.masks(10n,prefix)),65536n),
      Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},Upper.masks(10n,prefix),Upper.columns(Upper.masks(10n,prefix)),cap,fuel) : Upper.Receipt}

# Guarantees: the public adaptive counter returns exact zero whenever any compiled column lacks an option.
# Why it matters: this branch needs neither digit arithmetic nor a successful counting run.
law codec_roof_missing_option_receipt:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +fuel: Nat
  for inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}
  for absent: {allowed(prefix) == False{} : Bool}
  {Bound.exact(Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},prefix,fuel) == Upper.Exact{Digits.NumberZero{}} : Upper.Receipt}

def key(cap: Nat) -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap}

def small(+prefix: +List<Bool>,+fuel: Nat) -> Bool:
  Upper.within(Upper.columns(Upper.masks(10n,prefix)),Nat.min(fuel,1024n))

def medium(+prefix: +List<Bool>) -> Bool:
  Upper.within(Upper.columns(Upper.masks(10n,prefix)),65536n)

def merged(+prefix: +List<Bool>,+cap: Nat,+fuel: Nat) -> Upper.Receipt:
  +fixed = Upper.masks(10n,prefix)
  Bound.result(Merge.query(~Merge.key,Band.build(key(cap),12n,fixed),Upper.columns(fixed),Merge.layout(10n),cap,fuel))

# Guarantees: large public prefix queries run the exact fixed row correction.
# Why it matters: the correction certificate applies to the public count on its large-product route.
law codec_roof_adaptive_large_correction:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +fuel: Nat
  for inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}
  for ready: {allowed(prefix) == True{} : Bool}
  for big: {small(prefix,fuel) == False{} : Bool}
  for large: {medium(prefix) == False{} : Bool}
  {Bound.exact(key(cap),prefix,fuel) == Bound.corrected_fixed(Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota()),key(cap),Upper.masks(10n,prefix),cap,fuel) : Upper.Receipt}

# Guarantees: when the intermediate public merge defers, the same fixed row correction supplies the result.
# Why it matters: a cutoff in the intermediate scan routes to correction with the original prefix, cap and fuel.
law codec_roof_adaptive_deferred_correction:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +fuel: Nat
  for inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}
  for ready: {allowed(prefix) == True{} : Bool}
  for big: {small(prefix,fuel) == False{} : Bool}
  for middle: {medium(prefix) == True{} : Bool}
  for deferred: {merged(prefix,cap,fuel) == Upper.Deferred{} : Upper.Receipt}
  {Bound.exact(key(cap),prefix,fuel) == Bound.corrected_fixed(Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota()),key(cap),Upper.masks(10n,prefix),cap,fuel) : Upper.Receipt}

# Guarantees: a supported small-product query reaches the direct counter with the same prefix, key and fuel.
# Why it matters: the direct count certificate can target the actual public dispatch.
law codec_roof_adaptive_small_dispatch:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +fuel: Nat
  for inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}
  for ready: {allowed(prefix) == True{} : Bool}
  for limited: {small(prefix,fuel) == True{} : Bool}
  {Bound.exact(key(cap),prefix,fuel) ==
    Bound.query_exact(Digits.lower_quota(),Digits.upper_quota(),True{},True{},medium(prefix),key(cap),
      Upper.masks(10n,prefix),Upper.columns(Upper.masks(10n,prefix)),cap,fuel) : Upper.Receipt}

# Guarantees: an exact intermediate merge receipt is returned unchanged by the public dispatcher.
# Why it matters: the public path preserves the count that the checked intermediate table produced.
law codec_roof_adaptive_merged_exact:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +fuel: Nat
  for +count: Digits.Number
  for inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}
  for ready: {allowed(prefix) == True{} : Bool}
  for big: {small(prefix,fuel) == False{} : Bool}
  for medium: {medium(prefix) == True{} : Bool}
  for exact: {merged(prefix,cap,fuel) == Upper.Exact{count} : Upper.Receipt}
  {Bound.exact(key(cap),prefix,fuel) == Upper.Exact{count} : Upper.Receipt}
