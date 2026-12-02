import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweepWide.bend as Production
import ./Arithmetic.bend as A
import ./BoardCodec.bend as Table
import ./CodecCapBound.bend as BoundProof
import ./CodecCapBoundLaws.bend as Bound
import ./CodecCapCompileLaws.bend as Laws
import ./CodecCapDifference.bend as FamilyProof
import ./CodecCapDifferenceLaws.bend as Family
import ./CodecCapMixed.bend as MixedCountProof
import ./CodecCapMixedLaws.bend as MixedCount
import ./CodecCapMixedDifference.bend as MixedProof
import ./CodecCapMixedDifferenceLaws.bend as Mixed
import ./CodecCapStatsLaws.bend as Stats
import ./CodecCapUnionLaws.bend as Union
import ./CodecDigitsLaws.bend as Values
import ./CodecPublicId.bend as GuardProof
import ./CodecPublicIdLaws.bend as Guard
import ./CodecPublicPlan.bend as StructuralProof
import ./CodecPublicPlanLaws.bend as Structural
import ./CodecPublicPrefixLaws.bend as Prefix
import ./CodecScalarCorrection.bend as Scalar
import ./CodecWide.bend as Arithmetic
import ./CodecWideSelectLaws.bend as Wide

def exact_retained(+base: Nat,+size: Digits.Number,+excluded: Nat,+kept: Nat,
  same: {Values.value(base,size) == Nat.add(excluded,kept) : Nat},
  receipt: Scalar.ScalarCorrection(base,11n,size,excluded)) ->
  Wide.Weight(base,11n,Filter.subtract_count_at(base,size,excluded),kept):
  (difference,valid) = receipt
  +value = Values.value(base,size)
  +sum = Nat.add(excluded,kept)
  +result = Filter.subtract_count_at(base,size,excluded)
  (Equal.trans(Nat,Values.value(base,result),Nat.sub(value,excluded),kept,difference,
    Equal.trans(Nat,Nat.sub(value,excluded),Nat.sub(sum,excluded),kept,
      Equal.cong(Nat,Nat,amount => Nat.sub(amount,excluded),value,sum,same),Table.shifted_sub(excluded,kept))),valid)

def remove_capacity(+quota: Nat,+size: Digits.Number,+excluded: Nat,+base_count: Nat,+kept: Nat,
  weight: Wide.Weight(1n+quota,11n,size,base_count), part: {base_count == Nat.add(excluded,kept) : Nat},
  small: {Nat.is_le(1n+excluded,Nat.mul(1n+quota,1n+quota)) == True{} : Bool}) ->
  Wide.Weight(1n+quota,11n,Filter.subtract_count_at(1n+quota,size,excluded),kept):
  (exact,canonical) = weight
  +radix : Nat = 1n+quota
  +value = Values.value(radix,size)
  +sum = Nat.add(excluded,kept)
  +same = Equal.trans(Nat,value,base_count,sum,exact,part)
  +covered = A.le_right(excluded,sum,value,Equal.sym(Nat,value,sum,same),Arithmetic.le_append(excluded,kept))
  exact_retained(radix,size,excluded,kept,same,Scalar.scalar_correction(quota,9n,size,excluded,canonical,small,covered))

def reloc_bound(+excluded: Nat,+base: Nat,+fixed: Nat,radix: {base == fixed : Nat},
  fit: {Nat.is_le(1n+excluded,Nat.mul(fixed,fixed)) == True{} : Bool}) ->
  {Nat.is_le(1n+excluded,Nat.mul(base,base)) == True{} : Bool}:
  A.le_right(1n+excluded,Nat.mul(fixed,fixed),Nat.mul(base,base),
    Equal.cong(Nat,Nat,n => Nat.mul(n,n),fixed,base,Equal.sym(Nat,base,fixed,radix)),fit)

def follows_plan(+base: Nat,+key: Catalog.Key,+format: Filter.Format,+excluded: Nat,
  compiled: {Production.compile_at(base,key) == Some{Production.WidePlan{Structural.initial(key),Structural.size_at(base,key)}} : Maybe<&2,Production.Codec<key>>},
  applies: {Filter.family_applies(key) == True{} : Bool}) ->
  {Filter.compile_format_at(base,key,format,_ => excluded) == Some{Laws.plan_at(base,key,format,excluded)} : Maybe<&2,Filter.Codec<key>>}:
  %Equal.sym(Maybe<&2,Production.Codec<key>>,Production.compile_at(base,key),
    Some{Production.WidePlan{Structural.initial(key),Structural.size_at(base,key)}},compiled) :
    {Filter.prepare_format_at(base,key,_,format,_ => excluded) == Some{Laws.plan_at(base,key,format,excluded)} : Maybe<&2,Filter.Codec<key>>}
  %Equal.sym(Bool,Filter.family_applies(key),True{},applies) :
    {Some{Filter.prepare_if_at(base,key,Production.WidePlan{Structural.initial(key),Structural.size_at(base,key)},format,_ => excluded,_)} ==
      Some{Laws.plan_at(base,key,format,excluded)} : Maybe<&2,Filter.Codec<key>>}
  {==}

def finish(+quota: Nat,+key: Catalog.Key,+format: Filter.Format,+excluded: Nat,+kept: Nat,
  +valid: {Catalog.valid(key) == True{} : Bool},+radix: {1n+quota == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  applies: {Filter.family_applies(key) == True{} : Bool},
  part: {Prefix.Count(key,[],Catalog.width(key)) == Nat.add(excluded,kept) : Nat},
  fits: {Nat.is_le(1n+excluded,Nat.mul(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()))) == True{} : Bool}) ->
  Laws.Compiled(1n+quota,key,format,excluded,kept):
  +base : Nat = 1n+quota
  (follows_plan(base,key,format,excluded,Structural.codec_structural_compile_plan(base,key,valid),applies),
    remove_capacity(quota,Structural.size_at(base,key),excluded,Prefix.Count(key,[],Catalog.width(key)),kept,
      Structural.codec_structural_compile_capacity(base,key,valid,radix),part,reloc_bound(excluded,base,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),radix,fits)))

def family_partition(+n: Nat,+extra: Nat,+width: {Nat.add(0n,n) == 200n : Nat}) ->
  {Prefix.Count(Stats.carrier_key(2n+extra),[],n) ==
    Nat.add(Filter.family_mass(Filter.family_start()),Codec.count(n,Family.keep_table(n,Family.at_prefix(0n,extra,WNil{})))) : Nat}:
  +state = Family.at_prefix(0n,extra,WNil{})
  +actual = Filter.family_mass(Filter.family_start())
  +cursor = Union.read_family(0n,Filter.family_start(),WNil{})
  +readout = Filter.family_mass(cursor)
  +model = Codec.count(n,Union.reference(n,cursor))
  +read = Equal.trans(Nat,actual,readout,model,
    Equal.cong(Filter.BucketCursor,Nat,Filter.family_mass,Filter.family_start(),cursor,{==}),
    Union.codec_cap_union_prefix_mass_exact(0n,n,WNil{},width))
  +kept = Codec.count(n,Family.keep_table(n,state))
  Equal.trans(Nat,Prefix.Count(Stats.carrier_key(2n+extra),[],n),Nat.add(model,kept),Nat.add(actual,kept),
    FamilyProof.prefix_partition(n,0n,extra,WNil{},width),
    Equal.cong(Nat,Nat,removed => Nat.add(removed,kept),model,actual,
      Equal.sym(Nat,actual,model,read)))

def mixed_partition(+n: Nat,+extra: Nat,+width: {Nat.add(0n,n) == 200n : Nat}) ->
  {Prefix.Count(Stats.carrier_key(2n+extra),[],n) ==
    Nat.add(Filter.mixed_mass(Filter.mixed_start()),Codec.count(n,Mixed.kept_table(n,Mixed.at(0n,extra,WNil{})))) : Nat}:
  +state = Mixed.at(0n,extra,WNil{})
  +actual = Filter.mixed_mass(Filter.mixed_start())
  +cursor = MixedCount.at(0n,WNil{})
  +readout = Filter.mixed_mass(cursor)
  +model = Codec.count(n,MixedCount.tree(n,cursor))
  +read = Equal.trans(Nat,actual,readout,model,
    Equal.cong(Filter.MixedCursor,Nat,Filter.mixed_mass,Filter.mixed_start(),cursor,{==}),
    MixedCount.codec_cap_mixed_prefix_count_exact(n,0n,WNil{},width))
  +kept = Codec.count(n,Mixed.kept_table(n,state))
  Equal.trans(Nat,Prefix.Count(Stats.carrier_key(2n+extra),[],n),Nat.add(model,kept),Nat.add(actual,kept),
    MixedProof.partition(n,state,MixedProof.Valid{extra,0n,WNil{},width,{==}}),
    Equal.cong(Nat,Nat,removed => Nat.add(removed,kept),model,actual,
      Equal.sym(Nat,actual,model,read)))

def family_fit(bound: Bound.RootBound<Filter.family_start(),Digits.upper_quota(),Digits.lower_quota()>) ->
  {Nat.is_le(1n+Filter.family_mass(Filter.family_start()),Nat.mul(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()))) == True{} : Bool}:
  Bound.Bounded{proof} = bound
  proof

def mixed_fit(bound: Bound.MixedRootBound<Filter.mixed_start(),Digits.upper_quota(),Digits.lower_quota()>) ->
  {Nat.is_le(1n+Filter.mixed_mass(Filter.mixed_start()),Nat.mul(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()))) == True{} : Bool}:
  Bound.MixedBounded{proof} = bound
  proof

def Laws.codec_compiled_two_cap_capacity(quota,extra,radix):
  +key = Stats.carrier_key(2n+extra)
  +n = Catalog.width(key)
  finish(quota,key,Filter.CountedFamily{},Filter.family_mass(Filter.family_start()),Codec.count(n,Family.keep_table(n,Family.at_prefix(0n,extra,WNil{}))),
    {==},radix,{==},family_partition(n,extra,{==}),family_fit(Bound.codec_two_cap_root_fits_two_digits()))

def Laws.codec_compiled_mixed_cap_capacity(quota,extra,radix):
  +key = Stats.carrier_key(2n+extra)
  +n = Catalog.width(key)
  finish(quota,key,Filter.MixedFamily{},Filter.mixed_mass(Filter.mixed_start()),Codec.count(n,Mixed.kept_table(n,Mixed.at(0n,extra,WNil{}))),
    {==},radix,{==},mixed_partition(n,extra,{==}),mixed_fit(Bound.codec_mixed_cap_root_fits_two_digits()))

def Laws.codec_compiled_cap_guard_exact(quota,key,format,excluded,count,id,compiled):
  (_,weight) = compiled
  Guard.codec_public_id_guard_exact(quota,id,Filter.capacity(key,Laws.plan_at(1n+quota,key,format,excluded)),count,weight)
