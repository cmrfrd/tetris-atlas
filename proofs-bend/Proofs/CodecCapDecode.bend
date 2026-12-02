import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Production
import ./CodecCapBound.bend as BoundProof
import ./CodecCapBoundLaws.bend as Bound
import ./CodecCapCompile.bend as CompileProof
import ./CodecCapCompileLaws.bend as Compile
import ./CodecCapDecodeLaws.bend as Laws
import ./CodecCapDifferenceLaws.bend as Family
import ./CodecCapMixedDifference.bend as MixedDiff
import ./CodecCapMixedDifferenceLaws.bend as Mixed
import ./CodecCapMixedLaws.bend as MixedAccept
import ./CodecCapMixedSelect.bend as MixedProof
import ./CodecCapUnionLaws.bend as Union
import ./CodecExclusionSelect.bend as SelectProof
import ./CodecExclusionSelectLaws.bend as Select
import ./CodecCapSelect.bend as FamilyProof
import ./CodecCapStatsLaws.bend as Stats
import ./CodecDigitsLaws.bend as Values
import ./CodecDigitSubtract.bend as Sub
import ./CodecPublicPlan.bend as Plan
import ./CodecPublicPlanLaws.bend as Structural
import ./CodecPublicPrefixReady.bend as ReadyProof
import ./CodecPublicWeights.bend as Weights
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecWideSelectLaws.bend as Wide
import ./Equality.bend as E

def guarded(+base: Nat,+n: Nat,+cursor: Sweep.Cursor,+format: Filter.Format,+excluded: Nat,+id: Digits.Number,
  +table: Codec.Table<n>,+allowed: Bool,
  read: {Bool.and(Digits.valid_through_at(base,11n,id),Nat.is_lt(Values.value(base,id),Codec.count(n,table))) == allowed : Bool},
  select: Sub.Valid(base,11n,id) ->
    {Filter.select_if_at(True{},base,n,cursor,format,excluded,id) == Codec.select(n,table,Values.value(base,id)) : Maybe<&2, Word(n)>}) ->
  {Filter.select_if_at(allowed,base,n,cursor,format,excluded,id) == Laws.expected(n,table,Values.value(base,id),allowed) : Maybe<&2, Word(n)>}:
  match allowed:
    case False{}: {==}
    case True{}:
      select(E.and_left(Digits.valid_through_at(base,11n,id),Nat.is_lt(Values.value(base,id),Codec.count(n,table)),read))

def public_decode(+quota: Nat,+key: Catalog.Key,+format: Filter.Format,+excluded: Nat,
  +table: Codec.Table<Catalog.width(key)>,+id: Digits.Number,
  compiled: Compile.Compiled(1n+quota,key,format,excluded,Codec.count(Catalog.width(key),table)),
  select: Sub.Valid(1n+quota,11n,id) ->
    {Filter.select_if_at(True{},1n+quota,Catalog.width(key),Structural.initial(key),format,excluded,id) ==
      Codec.select(Catalog.width(key),table,Values.value(1n+quota,id)) : Maybe<&2, Word(Catalog.width(key))>}) ->
  Laws.Decodes(1n+quota,key,format,excluded,table,id):
  +base = {1n+quota : Nat}
  +n = Catalog.width(key)
  +allow = Bool.and(Digits.valid_through_at(base,11n,id),Nat.is_lt(Values.value(base,id),Codec.count(n,table)))
  %Equal.sym(Bool,Digits.contains_at(base,id,Filter.capacity(key,Compile.plan_at(base,key,format,excluded))),allow,
    Compile.codec_compiled_cap_guard_exact(quota,key,format,excluded,Codec.count(n,table),id,compiled)) :
    {Filter.select_if_at(_,base,n,Structural.initial(key),format,excluded,id) ==
      Laws.expected(n,table,Values.value(base,id),allow) : Maybe<&2, Word(n)>}
  guarded(base,n,Structural.initial(key),format,excluded,id,table,allow,{==},select)

def ready_root(+base: Nat,+key: Catalog.Key,+n: Nat,
  valid: {Catalog.valid(key) == True{} : Bool},
  fits: {Nat.add(0n,n) == Catalog.width(key) : Nat},
  +radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}) ->
  Wide.Ready_using(~Production.mass_at,base,11n,n,Structural.initial(key),Codec.build(~Catalog.Key,~Catalog.structural,n,key,[])):
  +to = Structural.initial(key)
  +same = Equal.cong(Sweep.Cursor,Sweep.Cursor,c => Sweep.Cursor{Residual.rules(key),Columns.fields(c)},
    Dense.restrict(Catalog.width(key),to,[]),to,Plan.restrict_empty(Catalog.width(key),to))
  %same : Wide.Ready_using(~Production.mass_at,base,11n,n,_,Codec.build(~Catalog.Key,~Catalog.structural,n,key,[]))
  ReadyProof.ready_at(base,n,key,[],valid,fits,radix,Weights.radix_room(base,radix))

def family_step(cursor: Filter.BucketCursor,bit: Bool) -> Filter.BucketCursor:
  Filter.family_step(cursor,bit)

def select_family(+quota: Nat,+n: Nat,+extra: Nat,+cursor: Sweep.Cursor,+excluded: Nat,+id: Digits.Number,
  +width: {Nat.add(0n,n) == 200n : Nat},
  ready: Wide.Ready_using(~Production.mass_at,1n+quota,11n,n,cursor,Codec.build(~Catalog.Key,~Catalog.structural,n,Stats.carrier_key(2n+extra),[])),
  canonical: Sub.Valid(1n+quota,11n,id),
  exact: {Filter.family_mass(Filter.family_start()) == excluded : Nat},
  small: Select.FitsScalar(1n+quota,excluded)) ->
  {Filter.select_if_at(True{},1n+quota,n,cursor,Filter.CountedFamily{},excluded,id) ==
    Codec.select(n,Family.keep_table(n,Family.at_prefix(0n,extra,WNil{})),Values.value(1n+quota,id)) : Maybe<&2, Word(n)>}:
  +base = {1n+quota : Nat}
  +state = Family.at_prefix(0n,extra,WNil{})
  +pattern = Filter.family_start()
  +walk = Filter.select_if_at(True{},base,n,cursor,Filter.CountedFamily{},excluded,id)
  +index = Values.value(base,id)
  +kept = Select.kept(~Filter.BucketCursor,~family_step,~Union.accepts_family,n,Family.base_table(n,state),pattern)
  +table = Family.keep_table(n,state)
  Equal.trans(Maybe<&2,Word(n)>,walk,Codec.select(n,kept,index),Codec.select(n,table,index),
    Select.codec_native_exclusion_select_exact(~Filter.BucketCursor,~family_step,~Union.accepts_family,
      ~Filter.family_mass,~Production.mass_at,quota,9n,n,cursor,Family.base_table(n,state),pattern,excluded,id,
      ready,FamilyProof.ready(n,0n,extra,WNil{},width),canonical,exact,small),
    Equal.cong(Codec.Table<n>,Maybe<&2,Word(n)>,t => Codec.select(n,t,index),kept,table,FamilyProof.retained_exact(n,state)))

def mixed_step(cursor: Filter.MixedCursor,bit: Bool) -> Filter.MixedCursor:
  Filter.mixed_step(cursor,bit)

def select_mixed(+quota: Nat,+n: Nat,+extra: Nat,+cursor: Sweep.Cursor,+excluded: Nat,+id: Digits.Number,
  +width: {Nat.add(0n,n) == 200n : Nat},
  ready: Wide.Ready_using(~Production.mass_at,1n+quota,11n,n,cursor,Codec.build(~Catalog.Key,~Catalog.structural,n,Stats.carrier_key(2n+extra),[])),
  canonical: Sub.Valid(1n+quota,11n,id),
  exact: {Filter.mixed_mass(Filter.mixed_start()) == excluded : Nat},
  small: Select.FitsScalar(1n+quota,excluded)) ->
  {Filter.select_if_at(True{},1n+quota,n,cursor,Filter.MixedFamily{},excluded,id) ==
    Codec.select(n,Mixed.kept_table(n,Mixed.at(0n,extra,WNil{})),Values.value(1n+quota,id)) : Maybe<&2, Word(n)>}:
  +base = {1n+quota : Nat}
  +state = Mixed.at(0n,extra,WNil{})
  +pattern = Filter.mixed_start()
  +walk = Filter.select_if_at(True{},base,n,cursor,Filter.MixedFamily{},excluded,id)
  +index = Values.value(base,id)
  +kept = Select.kept(~Filter.MixedCursor,~mixed_step,~MixedAccept.accepts,n,Mixed.base_table(n,state),pattern)
  +table = Mixed.kept_table(n,state)
  Equal.trans(Maybe<&2,Word(n)>,walk,Codec.select(n,kept,index),Codec.select(n,table,index),
    Select.codec_native_exclusion_select_exact(~Filter.MixedCursor,~mixed_step,~MixedAccept.accepts,
      ~Filter.mixed_mass,~Production.mass_at,quota,9n,n,cursor,Mixed.base_table(n,state),pattern,excluded,id,
      ready,MixedProof.ready_at(n,state,MixedDiff.Valid{extra,0n,WNil{},width,{==}}),canonical,exact,small),
    Equal.cong(Codec.Table<n>,Maybe<&2,Word(n)>,t => Codec.select(n,t,index),kept,table,MixedProof.kept_agrees(n,state)))

def exclusion_fit_at(+excluded: Nat,+base: Nat,+configured: Nat,
  radix: {base == configured : Nat}, fit: {Nat.is_le(1n+excluded,Nat.mul(configured,configured)) == True{} : Bool}) ->
  Select.FitsScalar(base,excluded):
  CompileProof.reloc_bound(excluded,base,configured,radix,fit)

def Laws.codec_compiled_two_cap_decode_exact(quota,extra,id,radix):
  +key = Stats.carrier_key(2n+extra)
  +base = {1n+quota : Nat}
  +n = Catalog.width(key)
  +state = Family.at_prefix(0n,extra,WNil{})
  public_decode(quota,key,Filter.CountedFamily{},Filter.family_mass(Filter.family_start()),Family.keep_table(n,state),id,
    Compile.codec_compiled_two_cap_capacity(quota,extra,radix),
    ok => select_family(quota,n,extra,Structural.initial(key),Filter.family_mass(Filter.family_start()),id,{==},ready_root(base,key,n,{==},{==},radix),ok,{==},
      exclusion_fit_at(Filter.family_mass(Filter.family_start()),base,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),radix,
        CompileProof.family_fit(Bound.codec_two_cap_root_fits_two_digits()))))

def Laws.codec_compiled_mixed_cap_decode_exact(quota,extra,id,radix):
  +key = Stats.carrier_key(2n+extra)
  +base = {1n+quota : Nat}
  +n = Catalog.width(key)
  +state = Mixed.at(0n,extra,WNil{})
  public_decode(quota,key,Filter.MixedFamily{},Filter.mixed_mass(Filter.mixed_start()),Mixed.kept_table(n,state),id,
    Compile.codec_compiled_mixed_cap_capacity(quota,extra,radix),
    ok => select_mixed(quota,n,extra,Structural.initial(key),Filter.mixed_mass(Filter.mixed_start()),id,{==},ready_root(base,key,n,{==},{==},radix),ok,{==},
      exclusion_fit_at(Filter.mixed_mass(Filter.mixed_start()),base,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),radix,
        CompileProof.mixed_fit(Bound.codec_mixed_cap_root_fits_two_digits()))))
