# Share upper geometry for prefixes that differ only below row 12.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecRoofBandCount.bend as Band
import ./CodecRoofBound.bend as Bound
import ./CodecRoofCount.bend as Count
import ./CodecRoofFrontier.bend as Frontier
import ./CodecRoofMerge.bend as Merge
import ./CodecRoofUpper.bend as Upper

def same_upper(first: +List<Count.Fixed>,second: +List<Count.Fixed>) -> Bool:
  match first second:
    case Nil{} Nil{}: True{}
    case Con{Count.Fixed{a,b},tail} Con{Count.Fixed{c,d},rest}:
      Bool.and(U32.is_eq(U32.shrn(a,12n),U32.shrn(c,12n)),
        Bool.and(U32.is_eq(U32.shrn(b,12n),U32.shrn(d,12n)),same_upper(tail,rest)))
    case _ _: False{}

type Tree is Data:
  NoCount{}
  SpectrumLeaf{spectrum: Merge.Spectrum}
  MixedRow{whole: Tree, empty: Tree, full: Tree}

def spectrum(schedule: +List<+List<Upper.Byte>>,depth: Nat,cap: Nat,fuel: Nat) -> Merge.Spectrum:
  Merge.begin(~Merge.scan_charged,~Merge.relaxed_key,schedule,
    Merge.layout_limited(depth,2097152n),cap,fuel,Frontier.compile())

def load(legal: Bool,schedule: +List<+List<Upper.Byte>>,depth: Nat,cap: Nat,fuel: Nat) -> Tree:
  match legal:
    case False{}: NoCount{}
    case True{}: SpectrumLeaf{spectrum(schedule,depth,cap,fuel)}

def load_leaf(fixed: +List<Count.Fixed>,ones: U32,zeros: U32,depth: Nat,cap: Nat,fuel: Nat) -> Tree:
  +options = Bound.columns(fixed,ones,zeros)
  load(List.all(&2,+List<Upper.Byte>,Upper.nonempty,options),options,depth,cap,fuel)

def uniform(open: Bool,make: Unit -> Tree) -> Tree:
  match open:
    case False{}: NoCount{}
    case True{}: make(Unit{})

def prepare_rows(rows: Nat,+fixed: +List<Count.Fixed>,+cap: Nat,+fuel: Nat,
  +known: Bound.Restriction,+ones: U32,+zeros: U32,+used: Nat) -> Tree:
  match rows:
    case 0n: load_leaf(fixed,ones,zeros,Bound.depth_for(used),cap,fuel)
    case 1n++k:
      Bound.Restriction{seen_ones,seen_zeros} = known
      +bit = U32.shln(1,k)
      MixedRow{prepare_rows(k,fixed,cap,fuel,known,ones,zeros,used),
        uniform(Bound.row_open(seen_ones,k),_ => prepare_rows(k,fixed,cap,fuel,known,ones,U32.or(zeros,bit),1n+used)),
        uniform(Bound.row_open(seen_zeros,k),_ => prepare_rows(k,fixed,cap,fuel,known,U32.or(ones,bit),zeros,1n+used))}

def weighted(spec: Merge.Spectrum,cache: Maybe<&1,Band.Cache>,fuel: Nat) -> Upper.Receipt:
  match cache:
    case None{}: Upper.Exact{Digits.NumberZero{}}
    case Some{table}: Bound.result(Merge.join_count(spec,table,fuel))

def evaluate(tree: Tree,+base: Nat,+key: Catalog.Key,+fixed: +List<Count.Fixed>,+fuel: Nat) -> Upper.Receipt:
  match tree:
    case NoCount{}: Upper.Exact{Digits.NumberZero{}}
    case SpectrumLeaf{spec}: weighted(spec,Band.build(key,12n,fixed),fuel)
    case MixedRow{whole,empty,full}:
      Bound.correct_at(base,evaluate(whole,base,key,fixed,fuel),
        _ => evaluate(empty,base,key,fixed,fuel),_ => evaluate(full,base,key,fixed,fuel))

type Plan is Data:
  Plan{key: Catalog.Key, fuel: Nat, fixed: +List<Count.Fixed>, tree: Tree}

def prepare_fixed(+key: Catalog.Key,+cap: Nat,+fuel: Nat,+fixed: +List<Count.Fixed>) -> Plan:
  Plan{key,fuel,fixed,prepare_rows(7n,fixed,cap,fuel,Bound.known_rows(fixed,0,0),0,0,0n)}

def prepare_if(key: Catalog.Key,cap: Nat,prefix: +List<Bool>,fuel: Nat,fits: Bool) -> Maybe<&2,Plan>:
  match fits:
    case False{}: None{}
    case True{}: Some{prepare_fixed(key,cap,fuel,Upper.masks(10n,prefix))}

def open(+key: Catalog.Key,+prefix: +List<Bool>,fuel: Nat) -> Maybe<&2,Plan>:
  match key:
    case Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap}:
      prepare_if(key,cap,prefix,fuel,Nat.is_le(List.length(&2,Bool,prefix),200n))
    case _: None{}

def read_if(base: Nat,key: Catalog.Key,fuel: Nat,fixed: +List<Count.Fixed>,tree: Tree,agree: Bool) -> Upper.Receipt:
  match agree:
    case False{}: Upper.Unsupported{}
    case True{}: evaluate(tree,base,key,fixed,fuel)

def read_fixed(base: Nat,plan: Plan,+target: +List<Count.Fixed>) -> Upper.Receipt:
  Plan{key,fuel,fixed,tree} = plan
  read_if(base,key,fuel,target,tree,same_upper(fixed,target))

def read_prefix_at(base: Nat,plan: Plan,+prefix: +List<Bool>,fits: Bool) -> Upper.Receipt:
  match fits:
    case False{}: Upper.Unsupported{}
    case True{}: read_fixed(base,plan,Upper.masks(10n,prefix))

def read_at(quota: Nat,plan: Plan,+prefix: +List<Bool>) -> Upper.Receipt:
  read_prefix_at(1n+quota,plan,prefix,Nat.is_le(List.length(&2,Bool,prefix),200n))

def read(plan: Plan,prefix: +List<Bool>) -> Upper.Receipt:
  read_at(Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota()),plan,prefix)
