# Keep one prepared upper spectrum while the adaptive counter reads prefixes.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecRoofBound.bend as Bound
import ./CodecRoofCount.bend as Count
import ./CodecRoofSpectrum.bend as Spectrum
import ./CodecRoofUpper.bend as Upper

type Lookup is Data:
  Looked{saved: Maybe<&2,Spectrum.Plan>, receipt: Upper.Receipt}

def key(cap: Nat) -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap}

def read(base: Nat,+plan: Spectrum.Plan,target: +List<Count.Fixed>) -> Lookup:
  Looked{Some{plan},Spectrum.read_fixed(base,plan,target)}

def refresh(base: Nat,+cap: Nat,fuel: Nat,+target: +List<Count.Fixed>) -> Lookup:
  read(base,Spectrum.prepare_fixed(key(cap),cap,fuel,target),target)

def reuse(agree: Bool,base: Nat,plan: Spectrum.Plan,cap: Nat,fuel: Nat,target: +List<Count.Fixed>) -> Lookup:
  match agree:
    case True{}: read(base,plan,target)
    case False{}: refresh(base,cap,fuel,target)

def corrected(cache: Maybe<&2,Spectrum.Plan>,base: Nat,cap: Nat,fuel: Nat,+target: +List<Count.Fixed>) -> Lookup:
  match cache:
    case None{}: refresh(base,cap,fuel,target)
    case Some{+plan}:
      Spectrum.Plan{_,_,source,_} = plan
      reuse(Spectrum.same_upper(source,target),base,plan,cap,fuel,target)

def dispatch(share: Bool,legal: Bool,small: Bool,medium: Bool,cache: Maybe<&2,Spectrum.Plan>,
  lower: Nat,upper: Nat,+cap: Nat,fuel: Nat,fixed: +List<Count.Fixed>,options: +List<+List<Upper.Byte>>) -> Lookup:
  match share legal small medium:
    case True{} True{} False{} False{}:
      corrected(cache,1n+Bound.correction_quota(upper,lower),cap,fuel,fixed)
    case _ _ _ _:
      Looked{cache,Bound.query_exact_with(~Bound.charged_leaf,lower,upper,legal,small,medium,key(cap),fixed,options,cap,fuel)}

def count_fixed(share: Bool,cache: Maybe<&2,Spectrum.Plan>,lower: Nat,upper: Nat,cap: Nat,+fuel: Nat,
  +fixed: +List<Count.Fixed>) -> Lookup:
  +options = Upper.columns(fixed)
  dispatch(share,List.all(&2,+List<Upper.Byte>,Upper.nonempty,options),
    Upper.within(options,Nat.min(fuel,1024n)),Upper.within(options,65536n),cache,lower,upper,cap,fuel,fixed,options)

def count_if(fits: Bool,share: Bool,cache: Maybe<&2,Spectrum.Plan>,lower: Nat,upper: Nat,cap: Nat,fuel: Nat,
  prefix: +List<Bool>) -> Lookup:
  match fits:
    case False{}: Looked{cache,Upper.Unsupported{}}
    case True{}: count_fixed(share,cache,lower,upper,cap,fuel,Upper.masks(10n,prefix))

def count_at(share: Bool,cache: Maybe<&2,Spectrum.Plan>,lower: Nat,upper: Nat,cap: Nat,fuel: Nat,+prefix: +List<Bool>) -> Lookup:
  count_if(Nat.is_le(List.length(&2,Bool,prefix),200n),share,cache,lower,upper,cap,fuel,prefix)

def count(share: Bool,cache: Maybe<&2,Spectrum.Plan>,cap: Nat,fuel: Nat,prefix: +List<Bool>) -> Lookup:
  count_at(share,cache,Digits.lower_quota(),Digits.upper_quota(),cap,fuel,prefix)

def can_share(remaining: Nat) -> Bool:
  Nat.is_lt(Nat.mod(remaining,20n),12n)

def demand(empty: Bool,share: Bool,cache: Maybe<&2,Spectrum.Plan>,cap: Nat,fuel: Nat,rev: +List<Bool>) -> Lookup:
  match empty:
    case True{}: Looked{cache,Upper.Exact{Digits.NumberZero{}}}
    case False{}: count(share,cache,cap,fuel,List.reverse(&2,Bool,rev))
