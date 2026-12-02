# Ignore the upper-row occupancy tests in the weighted count, then charge
# every missing or full row separately. Overlap makes the resulting bound
# conservative. Lower rows still satisfy the same structural constraints.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecRoofBandCount.bend as Band
import ./CodecRoofCount.bend as Count
import ./CodecRoofMerge.bend as Merge
import ./CodecRoofUpper.bend as Upper
import ./CodecRoofWeights.bend as Weights

type Case is Data:
  Any{}
  EmptyRow{row: Nat}
  FullRow{row: Nat}

type Restriction is Data:
  Restriction{ones: U32, zeros: U32}

def restriction(test: Case) -> Restriction:
  match test:
    case Any{}: Restriction{0,0}
    case EmptyRow{row}: Restriction{0,U32.shln(1,row)}
    case FullRow{row}: Restriction{U32.shln(1,row),0}

def valid(test: Case) -> Bool:
  match test:
    case Any{}: True{}
    case EmptyRow{row}: Nat.is_lt(row,8n)
    case FullRow{row}: Nat.is_lt(row,8n)

def columns(fixed: +List<Count.Fixed>, +required: U32, +forbidden: U32) -> +List<+List<Upper.Byte>>:
  match fixed:
    case Nil{}: []
    case Con{Count.Fixed{ones,zeros}, rest}:
      Con{Upper.options(240n,U32.or(required,U32.shrn(ones,12n)),U32.or(forbidden,U32.shrn(zeros,12n))),
        columns(rest,required,forbidden)}

def scan_with(~stage: Merge.StageScan(),legal: Bool,key: Catalog.Key,fixed: +List<Count.Fixed>,
  schedule: +List<+List<Upper.Byte>>,depth: Nat,cap: Nat,fuel: Nat) -> Merge.Report:
  match legal:
    case False{}: Merge.Report{Upper.Exact{Digits.NumberZero{}},0n,Merge.Size{0n,0n}}
    case True{}:
      Merge.query_with(~stage,~Merge.relaxed_key,Band.build(key,12n,fixed),schedule,Merge.layout_limited(depth,2097152n),cap,fuel)

def scan(legal: Bool,key: Catalog.Key,fixed: +List<Count.Fixed>,schedule: +List<+List<Upper.Byte>>,depth: Nat,cap: Nat,fuel: Nat) -> Merge.Report:
  scan_with(~Merge.scan_layer(~Weights.add,~Merge.relaxed_key),legal,key,fixed,schedule,depth,cap,fuel)

def measure_with(~stage: Merge.StageScan(),key: Catalog.Key,+fixed: +List<Count.Fixed>,picked: Restriction,depth: Nat,cap: Nat,fuel: Nat) -> Merge.Report:
  Restriction{ones,zeros} = picked
  +schedule = columns(fixed,ones,zeros)
  scan_with(~stage,List.all(&2,+List<Upper.Byte>,Upper.nonempty,schedule),key,fixed,schedule,depth,cap,fuel)

def measure(key: Catalog.Key,+fixed: +List<Count.Fixed>,picked: Restriction,depth: Nat,cap: Nat,fuel: Nat) -> Merge.Report:
  measure_with(~Merge.scan_layer(~Weights.add,~Merge.relaxed_key),key,fixed,picked,depth,cap,fuel)

def run(+key: Catalog.Key, prefix: +List<Bool>, test: Case, depth: Nat, fuel: Nat, ready: Bool) -> Merge.Report:
  match key ready:
    case Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap} True{}:
      measure(key,Upper.masks(10n,prefix),restriction(test),depth,cap,fuel)
    case _ _: Merge.Report{Upper.Unsupported{},0n,Merge.Size{0n,0n}}

def count(key: Catalog.Key, +prefix: +List<Bool>, +test: Case, +depth: Nat, fuel: Nat) -> Merge.Report:
  +bounded = Bool.and(Nat.is_le(1n,depth),Nat.is_le(depth,18n))
  run(key,prefix,test,depth,fuel,Bool.and(bounded,Bool.and(Nat.is_le(List.length(&2,Bool,prefix),200n),valid(test))))

def subtract(order: Cmp, whole: Digits.Number, penalties: Digits.Number) -> Digits.Number:
  match order:
    case LT{}: Digits.NumberZero{}
    case _: Digits.subtract(whole,penalties,0n)

def lower(+whole: Digits.Number, +penalties: Digits.Number) -> Digits.Number:
  subtract(Digits.cmp(whole,penalties),whole,penalties)

def exact_difference_at(base: Nat, order: Cmp, whole: Digits.Number, penalties: Digits.Number) -> Upper.Receipt:
  match order:
    case LT{}: Upper.Unsupported{}
    case _: Upper.Exact{Digits.subtract_at(base,whole,penalties,0n)}

def remove_full_at(+base: Nat, +whole: Digits.Number, empty: Digits.Number, removed_full: Upper.Receipt) -> Upper.Receipt:
  match removed_full:
    case Upper.Exact{full}:
      +count = Digits.add_at(base,empty,full)
      exact_difference_at(base,Digits.cmp(whole,count),whole,count)
    case _: removed_full

def remove_empty_at(base: Nat, whole: Digits.Number, removed_empty: Upper.Receipt, next: Unit -> Upper.Receipt) -> Upper.Receipt:
  match removed_empty:
    case Upper.Exact{loss}: remove_full_at(base,whole,loss,next(Unit{}))
    case _: removed_empty

def correct_at(base: Nat, whole: Upper.Receipt, empty: Unit -> Upper.Receipt, full: Unit -> Upper.Receipt) -> Upper.Receipt:
  match whole:
    case Upper.Exact{amount}: remove_empty_at(base,amount,empty(Unit{}),full)
    case _: whole

def depth_for(fixed_rows: Nat) -> Nat:
  match fixed_rows:
    case 4n: 15n
    case 5n: 12n
    case 6n: 9n
    case 7n+k: 6n
    case _: 16n

def result(report: Merge.Report) -> Upper.Receipt:
  Merge.Report{receipt,_,_} = report
  receipt

def known_rows(fixed: +List<Count.Fixed>, +ones: U32, +zeros: U32) -> Restriction:
  match fixed:
    case Nil{}: Restriction{U32.shrn(ones,12n),U32.shrn(zeros,12n)}
    case Con{Count.Fixed{yes,no},rest}:
      known_rows(rest,U32.or(ones,yes),U32.or(zeros,no))

def uniform(allowed: Bool, measure: Unit -> Upper.Receipt) -> Upper.Receipt:
  match allowed:
    case False{}: Upper.Exact{Digits.NumberZero{}}
    case True{}: measure(Unit{})

def row_open(seen: U32,row: Nat) -> Bool:
  U32.is_zero(U32.and(seen,U32.shln(1,row)))

def RowLeaf(~D: Data) -> Type:
  @+context: D -> Restriction -> Nat -> Upper.Receipt

# Each subtraction uses the same constraints on all previously corrected
# rows. A fixed occupied cell precludes the empty penalty and vice versa.
# Row 19 is mixed because acceptance requires separated runs there.
def correct_rows(~D: Data,~leaf: RowLeaf(~D),+context: D,+base: Nat,rows: Nat,+known: Restriction,
  +ones: U32,+zeros: U32,+fixed_rows: Nat) -> Upper.Receipt:
  match rows:
    case 0n:
      leaf(context,Restriction{ones,zeros},depth_for(fixed_rows))
    case 1n++k:
      Restriction{seen_ones,seen_zeros} = known
      +bit = U32.shln(1,k)
      correct_at(base,correct_rows(~D,~leaf,context,base,k,known,ones,zeros,fixed_rows),
        _ => uniform(row_open(seen_ones,k),
          _ => correct_rows(~D,~leaf,context,base,k,known,ones,U32.or(zeros,bit),1n+fixed_rows)),
        _ => uniform(row_open(seen_zeros,k),
          _ => correct_rows(~D,~leaf,context,base,k,known,U32.or(ones,bit),zeros,1n+fixed_rows)))

type RowQuery is Data:
  RowQuery{key: Catalog.Key, fixed: +List<Count.Fixed>, cap: Nat, fuel: Nat}

def row_leaf(+query: RowQuery,picked: Restriction,depth: Nat) -> Upper.Receipt:
  RowQuery{key,fixed,cap,fuel} = query
  result(measure(key,fixed,picked,depth,cap,fuel))

def row_known(+query: RowQuery) -> Restriction:
  RowQuery{_,fixed,_,_} = query
  known_rows(fixed,0,0)

def correction_quota(+upper: Nat,+lower: Nat) -> Nat:
  Nat.add(lower,Nat.mul(upper,1n+lower))

def corrected_fixed_with(~leaf: RowLeaf(~RowQuery),+quota: Nat,+key: Catalog.Key,+fixed: +List<Count.Fixed>,cap: Nat,fuel: Nat) -> Upper.Receipt:
  +query : RowQuery = RowQuery{key,fixed,cap,fuel}
  correct_rows(~RowQuery,~leaf,query,1n+quota,7n,row_known(query),0,0,0n)

def corrected_fixed(+quota: Nat,+key: Catalog.Key,+fixed: +List<Count.Fixed>,cap: Nat,fuel: Nat) -> Upper.Receipt:
  corrected_fixed_with(~row_leaf,quota,key,fixed,cap,fuel)

def corrected_if_with(~leaf: RowLeaf(~RowQuery),+key: Catalog.Key,prefix: +List<Bool>,fuel: Nat,allowed: Bool) -> Upper.Receipt:
  match key allowed:
    case Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap} True{}:
      corrected_fixed_with(~leaf,correction_quota(Digits.upper_quota(),Digits.lower_quota()),key,Upper.masks(10n,prefix),cap,fuel)
    case _ _: Upper.Unsupported{}

def corrected_if(+key: Catalog.Key,prefix: +List<Bool>,fuel: Nat,allowed: Bool) -> Upper.Receipt:
  corrected_if_with(~row_leaf,key,prefix,fuel,allowed)

def corrected(+key: Catalog.Key, +prefix: +List<Bool>, fuel: Nat) -> Upper.Receipt:
  corrected_if(key,prefix,fuel,Nat.is_le(List.length(&2,Bool,prefix),200n))

def charged_leaf(+query: RowQuery,picked: Restriction,depth: Nat) -> Upper.Receipt:
  RowQuery{key,fixed,cap,fuel} = query
  result(measure_with(~Merge.scan_charged,key,fixed,picked,depth,cap,fuel))

def charged_config(key: Catalog.Key,allowed: Bool) -> Maybe<&2,Nat>:
  match key allowed:
    case Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap} True{}: Some{cap}
    case _ _: None{}

def charged_from(+quota: Nat,config: Maybe<&2,Nat>,+prefix: +List<Bool>,+fuel: Nat) -> Upper.Receipt:
  match config:
    case None{}: Upper.Unsupported{}
    case Some{+cap}: corrected_fixed_with(~charged_leaf,quota,
      Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},Upper.masks(10n,prefix),cap,fuel)

# Opt-in grouped scanner for the row-correction path.
def corrected_charged_at(+quota: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+fuel: Nat) -> Upper.Receipt:
  charged_from(quota,charged_config(key,Nat.is_le(List.length(&2,Bool,prefix),200n)),prefix,fuel)

def corrected_charged(+key: Catalog.Key,+prefix: +List<Bool>,+fuel: Nat) -> Upper.Receipt:
  corrected_charged_at(correction_quota(Digits.upper_quota(),Digits.lower_quota()),key,prefix,fuel)

def fallback(first: Upper.Receipt, next: Unit -> Upper.Receipt) -> Upper.Receipt:
  match first:
    case Upper.Deferred{}: next(Unit{})
    case _: first

# Direct enumeration has low overhead on tiny products. The merged
# table with row summaries handles intermediate products. Row correction
# uses the wider bounded table when the intermediate budget cannot finish.
def query_exact_with(~leaf: RowLeaf(~RowQuery),lower: Nat, upper: Nat, legal: Bool, small: Bool, medium: Bool, +key: Catalog.Key, +fixed: +List<Count.Fixed>,
  options: +List<+List<Upper.Byte>>, +cap: Nat, +fuel: Nat) -> Upper.Receipt:
  match legal small medium:
    case False{} _ _: Upper.Exact{Digits.NumberZero{}}
    case True{} True{} _: Upper.count_cached(Digits.radix_at(upper,lower),Band.build(key,12n,fixed),cap,options)
    case True{} False{} True{}:
      fallback(result(Merge.query(~Merge.key,Band.build(key,12n,fixed),options,Merge.layout(10n),cap,fuel)),
        _ => corrected_fixed_with(~leaf,correction_quota(upper,lower),key,fixed,cap,fuel))
    case True{} False{} False{}: corrected_fixed_with(~leaf,correction_quota(upper,lower),key,fixed,cap,fuel)

def query_exact(lower: Nat, upper: Nat, legal: Bool, small: Bool, medium: Bool, key: Catalog.Key, fixed: +List<Count.Fixed>,
  options: +List<+List<Upper.Byte>>, cap: Nat, fuel: Nat) -> Upper.Receipt:
  query_exact_with(~row_leaf,lower,upper,legal,small,medium,key,fixed,options,cap,fuel)

def exact_domain_with(~leaf: RowLeaf(~RowQuery),lower: Nat,upper: Nat,+key: Catalog.Key, prefix: +List<Bool>, +fuel: Nat, allowed: Bool) -> Upper.Receipt:
  match key allowed:
    case Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,+cap} True{}:
      +fixed = Upper.masks(10n,prefix)
      +options = Upper.columns(fixed)
      query_exact_with(~leaf,lower,upper,
        List.all(&2,+List<Upper.Byte>,Upper.nonempty,options),
        Upper.within(options,Nat.min(fuel,1024n)),Upper.within(options,65536n),key,fixed,options,cap,fuel)
    case _ _: Upper.Unsupported{}

def exact_domain(key: Catalog.Key, prefix: +List<Bool>, fuel: Nat, allowed: Bool) -> Upper.Receipt:
  exact_domain_with(~row_leaf,Digits.lower_quota(),Digits.upper_quota(),key,prefix,fuel,allowed)

def exact(+key: Catalog.Key, +prefix: +List<Bool>, +fuel: Nat) -> Upper.Receipt:
  exact_domain(key,prefix,fuel,Nat.is_le(List.length(&2,Bool,prefix),200n))

# Keep the adaptive small and intermediate routes, and group only correction charges.
def exact_charged(+key: Catalog.Key, +prefix: +List<Bool>, +fuel: Nat) -> Upper.Receipt:
  exact_domain_with(~charged_leaf,Digits.lower_quota(),Digits.upper_quota(),key,prefix,fuel,Nat.is_le(List.length(&2,Bool,prefix),200n))
