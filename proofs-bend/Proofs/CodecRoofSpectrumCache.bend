import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofSpectrum.bend as Spectrum
import ../Tetris/CodecRoofSpectrumCache.bend as Cache
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofSpectrum.bend as SpectrumProof
import ./CodecRoofSpectrumLaws.bend as Exact
import ./CodecRoofSpectrumCacheLaws.bend as Laws

def corrected(+base: Nat,+cap: Nat,+fuel: Nat,+fixed: +List<Count.Fixed>) -> Upper.Receipt:
  Bound.correct_rows(~Bound.RowQuery,~Bound.charged_leaf,Bound.RowQuery{Cache.key(cap),fixed,cap,fuel},base,7n,
    Bound.known_rows(fixed,0,0),0,0,0n)

def read_exact(+base: Nat,+cap: Nat,+fuel: Nat,+source: +List<Count.Fixed>,+target: +List<Count.Fixed>,
  same: {Spectrum.same_upper(source,target) == True{} : Bool}) ->
  Laws.Checked(cap,fuel,Cache.read(base,Spectrum.prepare_fixed(Cache.key(cap),cap,fuel,source),target),corrected(base,cap,fuel,target)):
  ((source,{==}),Exact.codec_roof_spectrum_read_exact(source,target,base,Cache.key(cap),cap,fuel,same))

def fresh(+base: Nat,+cap: Nat,+fuel: Nat,+fixed: +List<Count.Fixed>) ->
  Laws.Checked(cap,fuel,Cache.refresh(base,cap,fuel,fixed),corrected(base,cap,fuel,fixed)):
  read_exact(base,cap,fuel,fixed,fixed,Exact.codec_roof_spectrum_same_self(fixed))

def reuse(agree: Bool,+base: Nat,+cap: Nat,+fuel: Nat,+source: +List<Count.Fixed>,+target: +List<Count.Fixed>,
  same: {Spectrum.same_upper(source,target) == agree : Bool}) ->
  Laws.Checked(cap,fuel,Cache.reuse(agree,base,Spectrum.prepare_fixed(Cache.key(cap),cap,fuel,source),cap,fuel,target),
    corrected(base,cap,fuel,target)):
  match agree:
    case False{}: fresh(base,cap,fuel,target)
    case True{}: read_exact(base,cap,fuel,source,target,same)

def Laws.codec_roof_spectrum_cache_corrected_exact(cache,base,cap,fuel,fixed,ready):
  match cache:
    case None{}: fresh(base,cap,fuel,fixed)
    case Some{+plan}:
      (+source,same) = ready
      %Equal.sym(Spectrum.Plan,plan,Spectrum.prepare_fixed(Cache.key(cap),cap,fuel,source),same) :
        Laws.Checked(cap,fuel,Cache.corrected(Some{_},base,cap,fuel,fixed),corrected(base,cap,fuel,fixed))
      reuse(Spectrum.same_upper(source,fixed),base,cap,fuel,source,fixed,{==})

def dispatch(share: Bool,legal: Bool,small: Bool,medium: Bool,+cache: Maybe<&2,Spectrum.Plan>,
  +lower: Nat,+upper: Nat,+cap: Nat,+fuel: Nat,+fixed: +List<Count.Fixed>,+options: +List<+List<Upper.Byte>>,
  ready: Laws.Ready(cap,fuel,cache)) ->
  Laws.Checked(cap,fuel,Cache.dispatch(share,legal,small,medium,cache,lower,upper,cap,fuel,fixed,options),
    Bound.query_exact_with(~Bound.charged_leaf,lower,upper,legal,small,medium,Cache.key(cap),fixed,options,cap,fuel)):
  match share legal small medium:
    case False{} _ _ _: (ready,{==})
    case True{} False{} _ _: (ready,{==})
    case True{} True{} True{} _: (ready,{==})
    case True{} True{} False{} True{}: (ready,{==})
    case True{} True{} False{} False{}:
      Laws.codec_roof_spectrum_cache_corrected_exact(cache,1n+Bound.correction_quota(upper,lower),cap,fuel,fixed,ready)

def count_if(fits: Bool,share: Bool,+cache: Maybe<&2,Spectrum.Plan>,+lower: Nat,+upper: Nat,+cap: Nat,+fuel: Nat,
  prefix: +List<Bool>,ready: Laws.Ready(cap,fuel,cache)) ->
  Laws.Checked(cap,fuel,Cache.count_if(fits,share,cache,lower,upper,cap,fuel,prefix),
    Bound.exact_domain_with(~Bound.charged_leaf,lower,upper,Cache.key(cap),prefix,fuel,fits)):
  match fits:
    case False{}: (ready,{==})
    case True{}:
      +fixed = Upper.masks(10n,prefix)
      +options = Upper.columns(fixed)
      dispatch(share,List.all(&2,+List<Upper.Byte>,Upper.nonempty,options),
        Upper.within(options,Nat.min(fuel,1024n)),Upper.within(options,65536n),cache,lower,upper,cap,fuel,fixed,options,ready)

def Laws.codec_roof_spectrum_cache_count_exact(share,cache,lower,upper,cap,fuel,prefix,ready):
  count_if(Nat.is_le(List.length(&2,Bool,prefix),200n),share,cache,lower,upper,cap,fuel,prefix,ready)

def Laws.codec_roof_spectrum_cache_query_exact(empty,share,cache,cap,fuel,rev,ready):
  match empty:
    case True{}: (ready,{==})
    case False{}:
      Laws.codec_roof_spectrum_cache_count_exact(share,cache,Digits.lower_quota(),Digits.upper_quota(),
        cap,fuel,List.reverse(&2,Bool,rev),ready)
