import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as A
import ./CodecArrayAllLaws.bend as All
import ./CodecFreeDigitNormal.bend as Free
import ./CodecFreeNativeDigits.bend as CountProof
import ./CodecFreeNativeDigitsLaws.bend as Count
import ./CodecHoleBoundLaws.bend as Cap
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofBandDigitsLaws.bend as Band
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepLiveResidueLaws.bend as Residue
import ./CodecRowSweepLiveAdmission.bend as Masks
import ./CodecRowSweepPrefixResidue.bend as NeedProof
import ./CodecRowSweepPrefixResidueLaws.bend as Need
import ./CodecRowSweepNativeCall.bend as CallProof
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecRowSweepTrackedNormal.bend as TrackProof
import ./CodecRowSweepTrackedNormalLaws.bend as Track
import ./CodecTrackedNativeDigitsLaws.bend as Laws

def native_add_step(+base: Nat,+a: Digits.Number,+b: Digits.Number,+exact: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  first: Band.Normal(base,a),second: Band.Normal(base,b)) -> Band.Normal(base,Digits.add(a,b)):
  +fixed = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +result = Digits.add(a,b)
  Free.retag(fixed,base,result,Equal.sym(Nat,base,fixed,exact),
    Band.codec_roof_native_add_normal(a,b,Free.retag(base,fixed,a,exact,first),Free.retag(base,fixed,b,exact,second)))

def native_add() -> @+base: Nat -> @+exact: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat} -> All.Closed(~Digits.Number,~Band.Normal,~Digits.add,base):
  +base => +exact => +a => +b => left => right => native_add_step(base,a,b,exact,left,right)

def scale_step(+base: Nat,+factor: Nat,+number: Digits.Number,+exact: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  fit: {Nat.is_le(factor,1716n) == True{} : Bool},valid: Band.Normal(base,number)) ->
  Band.Normal(base,Digits.scale_weight(factor,number)):
  +fixed = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +result = Digits.scale_weight(factor,number)
  Free.retag(fixed,base,result,Equal.sym(Nat,base,fixed,exact),
    Free.scaled_native(factor,number,A.le_trans(factor,1716n,Nat.pow(2n,14n),fit,{==}),
      Free.retag(base,fixed,number,exact,valid)))

def native_scale() -> @+base: Nat -> @+exact: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat} ->
  Track.ScaleClosed(~Digits.Number,~Band.Normal,~Digits.scale_weight,base):
  +base => +exact => +factor => +number => bound => ready => scale_step(base,factor,number,exact,bound,ready)

def checked(+base: Nat,+rows: Nat,+suffix: Nat,+cap: Nat,+quota: Nat,+need: Nat,+ones: U32,+zeros: U32,+common: U32,+occupied: U32,
  +exact: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},width: {Nat.is_le(suffix,13n) == True{} : Bool}) ->
  Band.Normal(base,Sweep.count_rows(~Digits.Number,~Digits.add,~Digits.scale_weight,
    ~Digits.scale_weight,~Digits.is_zero,~Digits.from_nat,True{},rows,Sweep.Limits{suffix,cap,1n+quota},need,ones,zeros,common,occupied)):
  +fixed = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +restore = Equal.sym(Nat,base,fixed,exact)
  Track.codec_row_sweep_tracked_closed(~Digits.Number,~Band.Normal,~Digits.add,~Digits.scale_weight,
    ~Digits.scale_weight,~Digits.is_zero,~Digits.from_nat,~(+b => {b == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}),~native_add(),~native_scale(),
    base,exact,rows,suffix,cap,quota,need,ones,zeros,common,occupied,
    Free.retag(fixed,base,Digits.from_nat(0n),restore,Free.zero_ready()),
    Free.retag(fixed,base,Digits.from_nat(1n),restore,Free.one_ready()),width)

def tracked_prefix(+base: Nat,+rows: Nat,+bottom: Nat,+suffix: Nat,+budget: Nat,+quota: Nat,+need: Nat,
  +ones: U32,+zeros: U32,+common: U32,+occupied: U32,+first: U32,+left: U32,
  exact: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  width: {Nat.is_le(suffix,13n) == True{} : Bool},
  enabled: {Call.tracks(rows,bottom,first,left,Factored.TailFactors{1n+quota,suffix,budget,need,ones,zeros,common,occupied,Factors.OnDemand{}}) == True{} : Bool}) ->
  Band.Normal(base,Sweep.count_prefix(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.scale_weight,~Digits.is_zero,~Digits.from_nat,
    rows,1n+bottom,U32.is_ne(first,0),U32.to_nat(left),Factored.TailFactors{1n+quota,suffix,budget,need,ones,zeros,common,occupied,Factors.OnDemand{}})):
  +factors : Factored.Prefix = Factored.TailFactors{1n+quota,suffix,budget,need,ones,zeros,common,occupied,Factors.OnDemand{}}
  +bounds : Sweep.Bounds = Sweep.Limits{suffix,budget,1n+quota}
  +run = Sweep.count_prefix(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.scale_weight,~Digits.is_zero,~Digits.from_nat,
    rows,1n+bottom,U32.is_ne(first,0),U32.to_nat(left),factors)
  +chosen = Sweep.count_rows(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.scale_weight,~Digits.is_zero,~Digits.from_nat,
    True{},rows,bounds,need,ones,zeros,common,occupied)
  +route = Equal.cong(Bool,Digits.Number,test =>
    Sweep.count_rows(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.scale_weight,~Digits.is_zero,~Digits.from_nat,
      test,rows,bounds,need,ones,zeros,common,occupied),Call.tracks(rows,bottom,first,left,factors),True{},enabled)
  %Equal.sym(Digits.Number,run,chosen,route) : Band.Normal(base,_)
  checked(base,rows,suffix,budget,quota,need,ones,zeros,common,occupied,exact,width)

def state_at(+base: Nat,+seen: Nat,+bottom: Nat,+suffix: Nat,+columns: Nat,+playable: Nat,+cap: Nat,state: Residual.State,
  exact: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  width: {Nat.is_le(suffix,13n) == True{} : Bool}) ->
  Laws.NormalAt(base,Nat.add(seen,1n+bottom),bottom,suffix,
    Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap},state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +rows = Nat.add(seen,1n+bottom)
      +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}
      +state : Residual.State = Residual.Live{common,occupied,current,left,residue}
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +actual = Count.count(rows,bottom,suffix,key,state)
      +prefix = Sweep.count_prefix(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.scale_weight,~Digits.is_zero,~Digits.from_nat,
        rows,1n+bottom,U32.is_ne(current,0),U32.to_nat(left),factors)
      enabled =>
        %Equal.sym(Digits.Number,actual,prefix,
          Call.codec_row_sweep_typed_count_call(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.scale_weight,~Digits.is_zero,~Digits.from_nat,
            seen,bottom,suffix,columns,playable,cap,common,occupied,current,left,residue)) : Band.Normal(base,_)
        tracked_prefix(base,rows,bottom,suffix,Cap.restored_cap(factors),Residue.quota(key),Need.need(factors),
          Masks.fixed_ones(factors),Masks.fixed_zeros(factors),common,occupied,current,left,exact,width,enabled)

def Laws.codec_row_sweep_native_tracked_normal(base,seen,bottom,suffix,playable,cap,done,upper,valid,exact):
  +rows = Nat.add(seen,1n+bottom)
  +columns = Live.columns(rows,suffix,done)
  +key = Live.key(rows,suffix,done,playable,cap)
  +prefix = Live.prefix_bits(rows,seen,done,upper)
  state_at(base,seen,bottom,suffix,columns,playable,cap,Native.reached(key,prefix),exact,
    CallProof.suffix_width(rows,suffix,done,playable,cap,valid))
