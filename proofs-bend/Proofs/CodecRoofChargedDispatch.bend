import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofChargedDispatchLaws.bend as Laws

def fallback(+prior: Upper.Receipt,+plain: Upper.Receipt,+grouped: Upper.Receipt) ->
  Laws.Route(Laws.deferred(prior),Bound.fallback(prior,_ => grouped),Bound.fallback(prior,_ => plain),grouped):
  match prior:
    case Upper.Deferred{}: {==}
    case Upper.Unsupported{}: {==}
    case Upper.Exact{_}: {==}

def selected(+lower: Nat,+upper: Nat,+legal: Bool,+small: Bool,+medium: Bool,
  +key: Catalog.Key,+fixed: +List<Count.Fixed>,+options: +List<+List<Upper.Byte>>,+cap: Nat,+fuel: Nat) ->
  Laws.Route(Laws.correction(legal,small,medium,_ => Laws.merged(key,fixed,options,cap,fuel)),
    Bound.query_exact_with(~Bound.charged_leaf,lower,upper,legal,small,medium,key,fixed,options,cap,fuel),
    Bound.query_exact_with(~Bound.row_leaf,lower,upper,legal,small,medium,key,fixed,options,cap,fuel),
    Bound.corrected_fixed_with(~Bound.charged_leaf,Bound.correction_quota(upper,lower),key,fixed,cap,fuel)):
  match legal small medium:
    case False{} _ _: {==}
    case True{} True{} _: {==}
    case True{} False{} True{}:
      +prior = Laws.merged(key,fixed,options,cap,fuel)
      +quota = Bound.correction_quota(upper,lower)
      fallback(prior,Bound.corrected_fixed_with(~Bound.row_leaf,quota,key,fixed,cap,fuel),
        Bound.corrected_fixed_with(~Bound.charged_leaf,quota,key,fixed,cap,fuel))
    case True{} False{} False{}: {==}

def domain(+lower: Nat,+upper: Nat,+prefix: +List<Bool>,+cap: Nat,+fuel: Nat,
  inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}) ->
  Laws.Route(Laws.query_mode(Laws.key(cap),Upper.masks(10n,prefix),Upper.columns(Upper.masks(10n,prefix)),cap,fuel),
    Bound.exact_domain_with(~Bound.charged_leaf,lower,upper,Laws.key(cap),prefix,fuel,Nat.is_le(List.length(&2,Bool,prefix),200n)),
    Bound.exact_domain_with(~Bound.row_leaf,lower,upper,Laws.key(cap),prefix,fuel,Nat.is_le(List.length(&2,Bool,prefix),200n)),
    Bound.corrected_fixed_with(~Bound.charged_leaf,Bound.correction_quota(upper,lower),Laws.key(cap),Upper.masks(10n,prefix),cap,fuel)):
  +length = Nat.is_le(List.length(&2,Bool,prefix),200n)
  +key = Laws.key(cap)
  +fixed = Upper.masks(10n,prefix)
  +options = Upper.columns(fixed)
  %Equal.sym(Bool,length,True{},inside) : Laws.Route(Laws.query_mode(key,fixed,options,cap,fuel),
    Bound.exact_domain_with(~Bound.charged_leaf,lower,upper,key,prefix,fuel,_),
    Bound.exact_domain_with(~Bound.row_leaf,lower,upper,key,prefix,fuel,_),
    Bound.corrected_fixed_with(~Bound.charged_leaf,Bound.correction_quota(upper,lower),key,fixed,cap,fuel))
  selected(lower,upper,List.all(&2,+List<Upper.Byte>,Upper.nonempty,options),
    Upper.within(options,Nat.min(fuel,1024n)),Upper.within(options,65536n),key,fixed,options,cap,fuel)

def Laws.codec_roof_charged_adaptive_route(prefix,cap,fuel,inside):
  domain(Digits.lower_quota(),Digits.upper_quota(),prefix,cap,fuel,inside)
