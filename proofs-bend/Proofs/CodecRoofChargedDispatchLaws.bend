import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper

# 421. Adaptive roof query with grouped correction

def deferred(prior: Upper.Receipt) -> Bool:
  match prior:
    case Upper.Deferred{}: True{}
    case _: False{}

def merged(key: Catalog.Key, fixed: +List<Count.Fixed>, options: +List<+List<Upper.Byte>>, cap: Nat, fuel: Nat) -> Upper.Receipt:
  Bound.result(Merge.query(~Merge.key,Band.build(key,12n,fixed),options,Merge.layout(10n),cap,fuel))

def correction(legal: Bool, small: Bool, medium: Bool, prior: Unit -> Upper.Receipt) -> Bool:
  match legal small medium:
    case True{} False{} False{}: True{}
    case True{} False{} True{}: deferred(prior(Unit{}))
    case _ _ _: False{}

def query_mode(+key: Catalog.Key,+fixed: +List<Count.Fixed>,+options: +List<+List<Upper.Byte>>,+cap: Nat,+fuel: Nat) -> Bool:
  correction(List.all(&2,+List<Upper.Byte>,Upper.nonempty,options),Upper.within(options,Nat.min(fuel,1024n)),
    Upper.within(options,65536n),_ => merged(key,fixed,options,cap,fuel))

def Route(group: Bool,+actual: Upper.Receipt,plain: Upper.Receipt,grouped: Upper.Receipt) -> Data:
  match group:
    case False{}: {actual == plain : Upper.Receipt}
    case True{}: {actual == grouped : Upper.Receipt}

def key(cap: Nat) -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap}

# Guarantees: for a fitting full-height prefix, a large product or an intermediate cutoff after the option and small-product checks selects grouped correction.
# Why it matters: the configured optimization changes exactly these expensive routes and preserves the ordinary receipt everywhere else.
law codec_roof_charged_adaptive_route:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +fuel: Nat
  for inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}
  -fits = Nat.is_le(List.length(&2,Bool,prefix),200n)
  -fixed = Upper.masks(10n,prefix)
  Route(query_mode(key(cap),fixed,Upper.columns(fixed),cap,fuel),
    Bound.exact_domain_with(~Bound.charged_leaf,Digits.lower_quota(),Digits.upper_quota(),key(cap),prefix,fuel,fits),
    Bound.exact_domain_with(~Bound.row_leaf,Digits.lower_quota(),Digits.upper_quota(),key(cap),prefix,fuel,fits),
    Bound.corrected_fixed_with(~Bound.charged_leaf,Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota()),
      key(cap),fixed,cap,fuel))
