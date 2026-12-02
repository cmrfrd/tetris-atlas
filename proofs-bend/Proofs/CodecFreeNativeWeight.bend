import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Production
import ./Arithmetic.bend as A
import ./BoardCodec.bend as BoardProof
import ./BoardCodecLaws.bend as Board
import ./CodecCatalogShort.bend as ShortProof
import ./CodecCatalogShortLaws.bend as Short
import ./CodecDigitPower.bend as PowerProof
import ./CodecDigitPowerLaws.bend as Power
import ./CodecDigitsLaws.bend as Values
import ./CodecFactorOrder.bend as Factor
import ./CodecFreeCount.bend as CountProof
import ./CodecFreeCountLaws.bend as Count
import ./CodecFreeDigitNormalLaws.bend as Normal
import ./CodecFreeDigitValueLaws.bend as Value
import ./CodecFreeNativeDigits.bend as NormalProof
import ./CodecFreeNativeDigitsLaws.bend as DigitCount
import ./CodecFreeNativeValue.bend as ValueProof
import ./CodecFreeNativeValueLaws.bend as Exact
import ./CodecFreeNativeWeightLaws.bend as Laws
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepLiveColumns.bend as LiveProof
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecRowSweepNativeTracked.bend as TrackedProof
import ./CodecRowSweepNativeTrackedLaws.bend as Tracked
import ./CodecScalarLift.bend as LiftProof
import ./CodecScalarLiftLaws.bend as Lift
import ./CodecWide.bend as W
import ./CodecWideSelectLaws.bend as Wide
import ./CodecWordPopulationLaws.bend as Words

def fixed_value(radix: Normal.Radix,+number: Digits.Number,+expected: Nat,
  exact: {Value.value(radix,number) == expected : Nat}) ->
  {Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),number) == expected : Nat}:
  Normal.Radix{+base,_,same,_} = radix
  +fixed = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  Equal.trans(Nat,Values.value(fixed,number),Values.value(base,number),expected,
    Equal.cong(Nat,Nat,b => Values.value(b,number),fixed,base,Equal.sym(Nat,base,fixed,same)),exact)

def fit(+number: Digits.Number,+expected: Nat,
  ready: Normal.Ready(Normal.native_radix(),number),
  exact: {Value.value(Normal.native_radix(),number) == expected : Nat},
  bound: {Nat.is_le(expected,Nat.pow(2n,291n)) == True{} : Bool}) ->
  Wide.Weight(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),11n,number,expected):
  (+limbs,normalized) = ready
  Power.codec_roof_native_leaf_digits_fit(limbs,number,expected,normalized,
    fixed_value(Normal.native_radix(),number,expected,exact),bound)

def from_state(+seen: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+prefix: +List<Bool>,state: Residual.State,
  normal: DigitCount.NormalAt(Nat.add(seen,1n+bottom),bottom,suffix,key,state),
  exact: Exact.ValueAt(seen,bottom,suffix,key,prefix,state),
  fits: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),291n) == True{} : Bool}) ->
  Laws.WeightAt(seen,bottom,suffix,key,prefix,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +rows = Nat.add(seen,1n+bottom)
      +remaining = Call.remaining(rows,bottom,suffix)
      +state : Residual.State = Residual.Live{common,occupied,current,left,residue}
      +saved = Words.seen(Route.grow(prefix,Words.Root{}))
      +table = Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved)
      +target = Codec.count(remaining,table)
      +limit = Nat.pow(2n,remaining)
      +disabled =>
        fit(DigitCount.count(rows,bottom,suffix,key,state),target,normal(disabled),exact(disabled),
          A.le_trans(target,limit,Nat.pow(2n,291n),
            Board.board_codec_count_fits_words(remaining,table,Board.board_codec_build_counted(~Catalog.Key,~Catalog.structural,remaining,key,saved)),
            W.pow_exponent(remaining,291n,2n,fits,{==})))

def Laws.codec_row_sweep_native_untracked_weight(seen,bottom,suffix,playable,cap,done,upper,valid,fits):
  +rows = Nat.add(seen,1n+bottom)
  +key = Live.key(rows,suffix,done,playable,cap)
  +prefix = Live.prefix_bits(rows,seen,done,upper)
  from_state(seen,bottom,suffix,key,prefix,Native.reached(key,prefix),
    DigitCount.codec_row_sweep_native_untracked_normal(seen,bottom,suffix,playable,cap,done,upper,valid),
    Exact.codec_row_sweep_native_untracked_catalog_value(seen,bottom,suffix,playable,cap,done,upper,valid),fits)

def exclude_short(+remaining: Nat,observed: Bool,checked: {Nat.is_le(remaining,4n) == observed : Bool},
  beyond: {Nat.is_le(remaining,47n) == False{} : Bool}) -> {observed == False{} : Bool}:
  match observed:
    case False{}: {==}
    case True{}:
      Empty.absurd({True{} == False{} : Bool},A.false_true(
        Equal.trans(Bool,False{},Nat.is_le(remaining,47n),True{},
          Equal.sym(Bool,Nat.is_le(remaining,47n),False{},beyond),A.le_trans(remaining,4n,47n,checked,{==}))))

def public_call(+base: Nat,+rules: Residual.Rules,+remaining: Nat,+common: U32,+occupied: U32,+current: U32,+left: U32,+residue: U32,
  +beyond: {Nat.is_le(remaining,47n) == False{} : Bool}) ->
  {Production.count_at(base,rules,remaining,Residual.Live{common,occupied,current,left,residue}) ==
    Sweep.count_with(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.scale_weight,~Digits.is_zero,~Digits.from_nat,
      rules,remaining,Residual.Live{common,occupied,current,left,residue}) : Digits.Number}:
  +short = Nat.is_le(remaining,4n)
  +plain = Nat.is_le(remaining,47n)
  +state : Residual.State = Residual.Live{common,occupied,current,left,residue}
  +result = Sweep.count_with(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.scale_weight,~Digits.is_zero,~Digits.from_nat,rules,remaining,state)
  Equal.trans(Digits.Number,Production.count_at(base,rules,remaining,state),Production.count_using(base,plain,rules,remaining,state),result,
    Equal.cong(Bool,Digits.Number,b => Production.count_short(base,b,rules,remaining,state),short,False{},exclude_short(remaining,short,{==},beyond)),
    Equal.cong(Bool,Digits.Number,b => Production.count_using(base,b,rules,remaining,state),plain,False{},beyond))

def transfer_weight(+base: Nat,+fuel: Nat,+actual: Digits.Number,+source: Digits.Number,+count: Nat,
  +same: {actual == source : Digits.Number},ready: Wide.Weight(base,fuel,source,count)) -> Wide.Weight(base,fuel,actual,count):
  (value,normal) = ready
  +old = Digits.valid_through_at(base,fuel,source)
  +new = Digits.valid_through_at(base,fuel,actual)
  (Equal.trans(Nat,Values.value(base,actual),Values.value(base,source),count,Equal.cong(Digits.Number,Nat,Values.value(base),actual,source,same),value),
    Equal.trans(Bool,new,old,True{},Equal.cong(Digits.Number,Bool,n => Digits.valid_through_at(base,fuel,n),actual,source,same),normal))

def public_at(+base: Nat,+seen: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+prefix: +List<Bool>,state: Residual.State,
  long: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),47n) == False{} : Bool},
  weight: Laws.WeightAt(seen,bottom,suffix,key,prefix,state)) -> Laws.PublicAt(base,seen,bottom,suffix,key,prefix,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +rows = Nat.add(seen,1n+bottom)
      +remaining = Call.remaining(rows,bottom,suffix)
      +saved = Words.seen(Route.grow(prefix,Words.Root{}))
      +target = Codec.count(remaining,Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved))
      +state : Residual.State = Residual.Live{common,occupied,current,left,residue}
      +rules = Residual.rules(key)
      disabled =>
        transfer_weight(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),11n,
          Production.count_at(base,rules,remaining,state),DigitCount.count(rows,bottom,suffix,key,state),target,
          public_call(base,rules,remaining,common,occupied,current,left,residue,long),weight(disabled))

def Laws.codec_row_sweep_public_untracked_wide_weight(seen,bottom,suffix,playable,cap,done,upper,valid,fits,long):
  +rows = Nat.add(seen,1n+bottom)
  +key = Live.key(rows,suffix,done,playable,cap)
  +prefix = Live.prefix_bits(rows,seen,done,upper)
  public_at(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),seen,bottom,suffix,key,prefix,Native.reached(key,prefix),long,
    Laws.codec_row_sweep_native_untracked_weight(seen,bottom,suffix,playable,cap,done,upper,valid,fits))

def scalar_call(+base: Nat,+rules: Residual.Rules,+remaining: Nat,+common: U32,+occupied: U32,+current: U32,+left: U32,+residue: U32,
  after_short: {Nat.is_le(remaining,4n) == False{} : Bool},scalar: {Nat.is_le(remaining,47n) == True{} : Bool}) ->
  {Production.count_at(base,rules,remaining,Residual.Live{common,occupied,current,left,residue}) ==
    Digits.from_nat_at(base,
      Sweep.count(rules,remaining,Residual.Live{common,occupied,current,left,residue})) : Digits.Number}:
  +short = Nat.is_le(remaining,4n)
  +small = Nat.is_le(remaining,47n)
  +state : Residual.State = Residual.Live{common,occupied,current,left,residue}
  +result = Digits.from_nat_at(base,Sweep.count(rules,remaining,state))
  Equal.trans(Digits.Number,Production.count_at(base,rules,remaining,state),Production.count_using(base,small,rules,remaining,state),result,
    Equal.cong(Bool,Digits.Number,b => Production.count_short(base,b,rules,remaining,state),short,False{},after_short),
    Equal.cong(Bool,Digits.Number,b => Production.count_using(base,b,rules,remaining,state),small,True{},scalar))

def fits_two(+base: Nat,capacity: {Nat.is_le(1n+Nat.pow(2n,47n),Nat.pow(base,2n)) == True{} : Bool}) ->
  {Nat.is_le(1n+Nat.pow(2n,47n),Nat.mul(base,base)) == True{} : Bool}:
  A.le_right(1n+Nat.pow(2n,47n),Nat.pow(base,2n),Nat.mul(base,base),
    Equal.cong(Nat,Nat,p => Nat.mul(base,p),Nat.mul(base,1n),base,Factor.mul_one(base)),capacity)

def two_limb_room() ->
  {Nat.is_le(1n+Nat.pow(2n,47n),Nat.mul(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()))) ==
    True{} : Bool}:
  +base = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  fits_two(base,PowerProof.fit(47n,2n,base,Nat.add(13n,14n),PowerProof.native_room(),{==}))

def replace_count(+base: Nat,+number: Digits.Number,+count: Nat,+target: Nat,
  same: {count == target : Nat},ready: Wide.Weight(base,11n,number,count)) -> Wide.Weight(base,11n,number,target):
  (value,digits) = ready
  (Equal.trans(Nat,Values.value(base,number),count,target,value,same),digits)

def bounded_square(+count: Nat,+target: Nat,+ceiling: Nat,+base: Nat,
  same: {count == target : Nat},within: {Nat.is_le(target,ceiling) == True{} : Bool},
  room: {Nat.is_le(1n+ceiling,Nat.mul(base,base)) == True{} : Bool}) ->
  {Nat.is_le(1n+count,Nat.mul(base,base)) == True{} : Bool}:
  A.le_trans(1n+count,1n+ceiling,Nat.mul(base,base),
    A.le_left(target,count,ceiling,Equal.sym(Nat,count,target,same),within),room)

def scalar_weight(+count: Nat,+target: Nat,+same: {count == target : Nat},
  room: {Nat.is_le(target,Nat.pow(2n,47n)) == True{} : Bool}) ->
  Wide.Weight(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),11n,
    Digits.from_nat_at(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),count),target):
  +base = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +number = Digits.from_nat_at(base,count)
  replace_count(base,number,count,target,same,Lift.codec_scalar_lift_native_weight()(count,
    bounded_square(count,target,Nat.pow(2n,47n),base,same,room,two_limb_room())))

def lift_in_base(+base: Nat,+count: Nat,+target: Nat,
  +same: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  exact: {count == target : Nat},room: {Nat.is_le(target,Nat.pow(2n,47n)) == True{} : Bool}) ->
  Wide.Weight(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),11n,Digits.from_nat_at(base,count),target):
  +fixed = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  transfer_weight(fixed,11n,Digits.from_nat_at(base,count),Digits.from_nat_at(fixed,count),target,
    Equal.cong(Nat,Digits.Number,r => Digits.from_nat_at(r,count),base,fixed,same),scalar_weight(count,target,exact,room))

def scalar_from_exact(+base: Nat,+rules: Residual.Rules,+remaining: Nat,+common: U32,+occupied: U32,+current: U32,+left: U32,+residue: U32,
  +table: Codec.Table<remaining>,counted: Board.Counted(remaining,table),
  after_short: {Nat.is_le(remaining,4n) == False{} : Bool},
  +small: {Nat.is_le(remaining,47n) == True{} : Bool},
  base_exact: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  exact: {Sweep.count(rules,remaining,Residual.Live{common,occupied,current,left,residue}) == Codec.count(remaining,table) : Nat}) ->
  Wide.Weight(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),11n,
    Production.count_at(base,rules,remaining,Residual.Live{common,occupied,current,left,residue}),Codec.count(remaining,table)):
  +fixed = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +state : Residual.State = Residual.Live{common,occupied,current,left,residue}
  +count = Sweep.count(rules,remaining,state)
  +target = Codec.count(remaining,table)
  transfer_weight(fixed,11n,Production.count_at(base,rules,remaining,state),Digits.from_nat_at(base,count),target,
    scalar_call(base,rules,remaining,common,occupied,current,left,residue,after_short,small),
    lift_in_base(base,count,target,base_exact,exact,
      A.le_trans(target,Nat.pow(2n,remaining),Nat.pow(2n,47n),
        Board.board_codec_count_fits_words(remaining,table,counted),W.pow_exponent(remaining,47n,2n,small,{==}))))

def scalar_at(+base: Nat,+seen: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+prefix: +List<Bool>,state: Residual.State,
  after_short: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),4n) == False{} : Bool},
  +small: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),47n) == True{} : Bool},
  base_exact: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  value: Count.NativeAt(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar_scale,~Sweep.scalar_zero,~Sweep.scalar,~Sweep.scalar,
    seen,bottom,suffix,key,prefix,state)) -> Laws.PublicAt(base,seen,bottom,suffix,key,prefix,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +rows = Nat.add(seen,1n+bottom)
      +remaining = Call.remaining(rows,bottom,suffix)
      +saved = Words.seen(Route.grow(prefix,Words.Root{}))
      +table = Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved)
      disabled =>
        scalar_from_exact(base,Residual.rules(key),remaining,common,occupied,current,left,residue,table,
          Board.board_codec_build_counted(~Catalog.Key,~Catalog.structural,remaining,key,saved),after_short,small,base_exact,value(disabled))

def Laws.codec_row_sweep_public_untracked_scalar_weight(seen,bottom,suffix,playable,cap,done,upper,valid,after_short,scalar):
  +rows = Nat.add(seen,1n+bottom)
  +key = Live.key(rows,suffix,done,playable,cap)
  +prefix = Live.prefix_bits(rows,seen,done,upper)
  scalar_at(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),seen,bottom,suffix,key,prefix,Native.reached(key,prefix),after_short,scalar,{==},
    Count.codec_row_sweep_scalar_untracked_catalog_count(seen,bottom,suffix,playable,cap,done,upper,valid))

def branch_count(-P: Type,+test: Bool,result: Bool,read: {test == result : Bool},
  yes: {test == True{} : Bool} -> P,no: {test == False{} : Bool} -> P) -> P:
  match result:
    case True{}: yes(read)
    case False{}: no(read)

def Laws.codec_row_sweep_public_untracked_weight(seen,bottom,suffix,playable,cap,done,upper,valid,fits,after_short):
  +rows = Nat.add(seen,1n+bottom)
  +remaining = Call.remaining(rows,bottom,suffix)
  +key = Live.key(rows,suffix,done,playable,cap)
  +prefix = Live.prefix_bits(rows,seen,done,upper)
  +state = Native.reached(key,prefix)
  +test = Nat.is_le(remaining,47n)
  branch_count(Laws.PublicAt(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),seen,bottom,suffix,key,prefix,state),
    test,test,{==},
    scalar => Laws.codec_row_sweep_public_untracked_scalar_weight(seen,bottom,suffix,playable,cap,done,upper,valid,after_short,scalar),
    wide => Laws.codec_row_sweep_public_untracked_wide_weight(seen,bottom,suffix,playable,cap,done,upper,valid,fits,wide))

def short_at(+base: Nat,+seen: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+prefix: +List<Bool>,state: Residual.State,
  weight: Wide.Weight(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),11n,
    Production.count_at(base,Residual.rules(key),Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),state),
    Codec.count(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),
      Codec.build(~Catalog.Key,~Catalog.structural,Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),key,Words.seen(Route.grow(prefix,Words.Root{})))))) ->
  Laws.PublicAt(base,seen,bottom,suffix,key,prefix,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{_,_,_,_,_}: _ => weight

def Laws.codec_row_sweep_public_untracked_weight_through_limit(seen,bottom,suffix,playable,cap,done,upper,valid,fits):
  +rows = Nat.add(seen,1n+bottom)
  +remaining = Call.remaining(rows,bottom,suffix)
  +key = Live.key(rows,suffix,done,playable,cap)
  +prefix = Live.prefix_bits(rows,seen,done,upper)
  +state = Native.reached(key,prefix)
  +base = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +test = Nat.is_le(remaining,4n)
  branch_count(Laws.PublicAt(base,seen,bottom,suffix,key,prefix,state),test,test,{==},
    short => short_at(base,seen,bottom,suffix,key,prefix,state,
      Short.codec_row_sweep_public_short_catalog_weight(base,base,key,prefix,remaining,valid,
        Live.codec_row_sweep_live_prefix_width(seen,bottom,suffix,done,upper),short,{==})),
    longer => Laws.codec_row_sweep_public_untracked_weight(seen,bottom,suffix,playable,cap,done,upper,valid,fits,longer))

def transfer_radix(+from: Nat,+to: Nat,+number: Digits.Number,+target: Nat,
  chosen: {from == to : Nat},ready: Wide.Weight(from,11n,number,target)) -> Wide.Weight(to,11n,number,target):
  %chosen : Wide.Weight(_,11n,number,target)
  ready

def scalar_both_at(+base: Nat,+seen: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+prefix: +List<Bool>,state: Residual.State,
  after_short: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),4n) == False{} : Bool},
  small: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),47n) == True{} : Bool},
  +base_exact: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  tracked: Tracked.TrackedAt(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar_scale,~Sweep.scalar_zero,~Sweep.scalar,~Unit,~(_ => Sweep.scalar),Unit{},
    Nat.add(seen,1n+bottom),bottom,suffix,key,prefix,state),
  free: Count.NativeAt(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar_scale,~Sweep.scalar_zero,~Sweep.scalar,~Sweep.scalar,
    seen,bottom,suffix,key,prefix,state)) -> Laws.ScalarAt(base,seen,bottom,suffix,key,prefix,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +rows = Nat.add(seen,1n+bottom)
      +remaining = Call.remaining(rows,bottom,suffix)
      +saved = Words.seen(Route.grow(prefix,Words.Root{}))
      +table = Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved)
      +test = Call.tracks(rows,bottom,current,left,Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue))
      +rules = Residual.rules(key)
      +count = Sweep.count(rules,remaining,Residual.Live{common,occupied,current,left,residue})
      +target = Codec.count(remaining,table)
      +fixed = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
      transfer_radix(fixed,base,Production.count_at(base,rules,remaining,Residual.Live{common,occupied,current,left,residue}),target,
        Equal.sym(Nat,base,fixed,base_exact),
        scalar_from_exact(base,rules,remaining,common,occupied,current,left,residue,table,
          Board.board_codec_build_counted(~Catalog.Key,~Catalog.structural,remaining,key,saved),after_short,small,base_exact,
          branch_count({count == target : Nat},test,test,{==},tracked,free)))

def scalar_call_at(+base: Nat,+seen: Nat,+bottom: Nat,+suffix: Nat,+playable: Nat,+cap: Nat,
  +done: +List<Word(Nat.add(seen,1n+bottom))>,+upper: Word(seen),
  +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool},
  after_short: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),4n) == False{} : Bool},
  scalar: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),47n) == True{} : Bool},
  base_exact: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}) ->
  Laws.ScalarAt(base,seen,bottom,suffix,Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap),
    Live.prefix_bits(Nat.add(seen,1n+bottom),seen,done,upper),
    Native.reached(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap),Live.prefix_bits(Nat.add(seen,1n+bottom),seen,done,upper))):
  +rows = Nat.add(seen,1n+bottom)
  +key = Live.key(rows,suffix,done,playable,cap)
  +prefix = Live.prefix_bits(rows,seen,done,upper)
  scalar_both_at(base,seen,bottom,suffix,key,prefix,Native.reached(key,prefix),after_short,scalar,base_exact,
    Tracked.codec_row_sweep_native_tracked_scalar(seen,bottom,suffix,playable,cap,done,upper,valid),
    Count.codec_row_sweep_scalar_untracked_catalog_count(seen,bottom,suffix,playable,cap,done,upper,valid))

def Laws.codec_row_sweep_public_scalar_weight(seen,bottom,suffix,playable,cap,done,upper,valid,after_short,scalar):
  scalar_call_at(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),seen,bottom,suffix,playable,cap,done,upper,valid,after_short,scalar,{==})
