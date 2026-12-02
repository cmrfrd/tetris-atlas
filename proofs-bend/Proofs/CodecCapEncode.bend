import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweepWide.bend as Production
import ./Arithmetic.bend as A
import ./BoardCodecLaws.bend as Dense
import ./CodecCapBoundLaws.bend as Bound
import ./CodecCapCompile.bend as CompileProof
import ./CodecCapCompileLaws.bend as Compile
import ./CodecCapDecode.bend as Decode
import ./CodecCapDecodeLaws.bend as Decoded
import ./CodecCapDifference.bend as FamilyProof
import ./CodecCapDifferenceLaws.bend as Family
import ./CodecCapEarlier.bend as FamilyEarlier
import ./CodecCapEncodeLaws.bend as Laws
import ./CodecCapMixedDifference.bend as MixedProof
import ./CodecCapMixedDifferenceLaws.bend as Mixed
import ./CodecCapMixedLaws.bend as MixedAccept
import ./CodecCapMixedQuery.bend as MixedQuery
import ./CodecCapRank.bend as FamilyRank
import ./CodecCapStatsLaws.bend as Stats
import ./CodecCapUnion.bend as UnionProof
import ./CodecCapUnionLaws.bend as Union
import ./CodecDigitsLaws.bend as Values
import ./CodecDigitSubtract.bend as Sub
import ./CodecExclusionRank.bend as Exact
import ./CodecExclusionReference.bend as Ref
import ./CodecExclusionSelectLaws.bend as Select
import ./CodecExclusionWalk.bend as Walk
import ./CodecPublicPlanLaws.bend as Structural
import ./CodecPublicPrefixReady.bend as Prefix
import ./CodecPublicWeights.bend as Weights
import ./CodecRoofDenseBudget.bend as BudgetProof
import ./CodecRoofDenseBudgetLaws.bend as Budget
import ./CodecWideRankLaws.bend as Rank
import ./CodecWideSelect.bend as SelectProof
import ./CodecWideSelectLaws.bend as Wide
import ./Equality.bend as E
import ./Policy.bend as BoolProof

def Observation(+n: Nat,+base: Codec.Table<n>,+kept: Codec.Table<n>,+word: Word(n),+removed: Nat,earlier: Filter.Earlier) -> Type:
  Exact.Fits(removed,earlier) & Walk.Ranks(Codec.rank(n,base,word),earlier,Codec.rank(n,kept,word))

def observed_relation(+n: Nat,+base: Codec.Table<n>,+kept: Codec.Table<n>,+drop: Codec.Table<n>,+word: Word(n),
  +earlier: Filter.Earlier, exact: {Ref.reference(n,drop,word) == earlier : Filter.Earlier},
  relation: Walk.Ranks(Codec.rank(n,base,word),Ref.reference(n,drop,word),Codec.rank(n,kept,word))) ->
  Walk.Ranks(Codec.rank(n,base,word),earlier,Codec.rank(n,kept,word)):
  %exact : Walk.Ranks(Codec.rank(n,base,word),_,Codec.rank(n,kept,word))
  relation

def observed(+n: Nat,+base: Codec.Table<n>,+kept: Codec.Table<n>,+drop: Codec.Table<n>,+word: Word(n),
  +removed: Nat,+earlier: Filter.Earlier, counted: Dense.Counted(n,drop),
  count: {Codec.count(n,drop) == removed : Nat},
  +exact: {Ref.reference(n,drop,word) == earlier : Filter.Earlier},
  relation: Walk.Ranks(Codec.rank(n,base,word),Ref.reference(n,drop,word),Codec.rank(n,kept,word))) ->
  Observation(n,base,kept,word,removed,earlier):
  (Exact.transport_bound(n,drop,word,removed,earlier,counted,count,exact),
    observed_relation(n,base,kept,drop,word,earlier,exact,relation))

def family_count(+n: Nat,+p: Nat,+word: Word(p),fits: {Nat.add(p,n) == 200n : Nat}) ->
  {Filter.family_mass(Union.at(p,word)) ==
    Codec.count(n,Ref.tree(~Filter.BucketCursor,~Decode.family_step,~Union.accepts_family,n,Union.at(p,word))) : Nat}:
  Union.codec_cap_union_prefix_mass_exact(p,n,word,fits)

def mixed_count(+n: Nat,+p: Nat,+word: Word(p),fits: {Nat.add(p,n) == 200n : Nat}) ->
  {Filter.mixed_mass(MixedAccept.at(p,word)) ==
    Codec.count(n,Ref.tree(~Filter.MixedCursor,~Decode.mixed_step,~MixedAccept.accepts,n,MixedAccept.at(p,word))) : Nat}:
  MixedAccept.codec_cap_mixed_prefix_count_exact(n,p,word,fits)

def family_observation(+n: Nat,+extra: Nat,+word: Word(n),+removed: Nat,
  +width: {Nat.add(0n,n) == 200n : Nat}, +exact: {Filter.family_mass(Filter.family_start()) == removed : Nat}) ->
  Observation(n,Codec.build(~Catalog.Key,~Catalog.structural,n,Stats.carrier_key(2n+extra),[]),
    Family.keep_table(n,Family.at_prefix(0n,extra,WNil{})),word,removed,Filter.earlier_format(n,Filter.CountedFamily{},removed,word)):
  +state = Family.at_prefix(0n,extra,WNil{})
  +pattern = Filter.family_start()
  +root = Union.at(0n,WNil{})
  +alias = Equal.cong(Filter.BucketCursor,Nat,Filter.family_mass,root,pattern,{==})
  +known = Equal.trans(Nat,Filter.family_mass(root),Filter.family_mass(pattern),removed,alias,exact)
  +drop = Ref.tree(~Filter.BucketCursor,~Decode.family_step,~Union.accepts_family,n,root)
  +prior = Ref.reference(n,drop,word)
  +actual = Filter.earlier_format(n,Filter.CountedFamily{},removed,word)
  +run = Walk.rooted_at(~Filter.BucketCursor,~Union.at,~UnionProof.push,~Decode.family_step,~Union.accepts_family,~Filter.family_mass,~200n,
    ~FamilyEarlier.advance,~family_count,n,0n,WNil{},word,removed,width,known)
  observed(n,Family.base_table(n,state),Family.keep_table(n,state),drop,word,removed,actual,
    Exact.count_tree(~Filter.BucketCursor,~Decode.family_step,~Union.accepts_family,n,root),
    Equal.trans(Nat,Codec.count(n,drop),Filter.family_mass(root),removed,
      Equal.sym(Nat,Filter.family_mass(root),Codec.count(n,drop),family_count(n,0n,WNil{},width)),known),
    Equal.sym(Filter.Earlier,actual,prior,run),
    FamilyRank.rank_partition(n,0n,extra,WNil{},word,width))

def mixed_observation(+n: Nat,+extra: Nat,+word: Word(n),+removed: Nat,
  +width: {Nat.add(0n,n) == 200n : Nat}, +exact: {Filter.mixed_mass(Filter.mixed_start()) == removed : Nat}) ->
  Observation(n,Codec.build(~Catalog.Key,~Catalog.structural,n,Stats.carrier_key(2n+extra),[]),
    Mixed.kept_table(n,Mixed.at(0n,extra,WNil{})),word,removed,Filter.earlier_format(n,Filter.MixedFamily{},removed,word)):
  +state = Mixed.at(0n,extra,WNil{})
  +pattern = Filter.mixed_start()
  +root = MixedAccept.at(0n,WNil{})
  +alias = Equal.cong(Filter.MixedCursor,Nat,Filter.mixed_mass,root,pattern,{==})
  +known = Equal.trans(Nat,Filter.mixed_mass(root),Filter.mixed_mass(pattern),removed,alias,exact)
  +drop = Ref.tree(~Filter.MixedCursor,~Decode.mixed_step,~MixedAccept.accepts,n,root)
  +prior = Ref.reference(n,drop,word)
  +actual = Filter.earlier_format(n,Filter.MixedFamily{},removed,word)
  +run = Walk.rooted_at(~Filter.MixedCursor,~MixedAccept.at,~UnionProof.push,~Decode.mixed_step,~MixedAccept.accepts,~Filter.mixed_mass,~200n,
    ~MixedQuery.advance,~mixed_count,n,0n,WNil{},word,removed,width,known)
  observed(n,Mixed.base_table(n,state),Mixed.kept_table(n,state),drop,word,removed,actual,
    Exact.count_tree(~Filter.MixedCursor,~Decode.mixed_step,~MixedAccept.accepts,n,root),
    Equal.trans(Nat,Codec.count(n,drop),Filter.mixed_mass(root),removed,
      Equal.sym(Nat,Filter.mixed_mass(root),Codec.count(n,drop),mixed_count(n,0n,WNil{},width)),known),
    Equal.sym(Filter.Earlier,actual,prior,run),
    MixedQuery.ranked(n,state,word,MixedProof.Valid{extra,0n,WNil{},width,{==}}))

def bound_digits(+quota: Nat,+n: Nat,+id: Digits.Number,+size: Digits.Number,+count: Nat,
  range: {Nat.is_lt(Values.value(1n+quota,id),count) == True{} : Bool},
  weight: Wide.Weight(1n+quota,11n,size,count),
  wide: Sub.Valid(1n+quota,Nat.add(n,11n),id)) ->
  Sub.Valid(1n+quota,11n,id):
  (exact,bound) = weight
  +base = {1n+quota : Nat}
  +index = Values.value(base,id)
  +upper = Values.value(base,size)
  +below = A.le_trans(index,1n+index,count,A.le_step(index,index,A.le_refl(index)),A.lt_succ_le(index,count,range))
  Budget.codec_digits_budget_by_value(quota,11n,n,id,size,wide,bound,
    A.le_right(index,count,upper,Equal.sym(Nat,upper,count,exact),below))

def within_rank(+quota: Nat,+n: Nat,+table: Codec.Table<n>,+word: Word(n),+size: Digits.Number,
  +result: Maybe<&2,Digits.Number>,
  proof: Dense.Encoding(n,table,word,Rank.value(1n+quota,result)),
  weight: Wide.Weight(1n+quota,11n,size,Codec.count(n,table)),
  wide: Rank.ValidRank(1n+quota,Nat.add(n,11n),result)) ->
  Rank.ValidRank(1n+quota,11n,result):
  match result:
    case None{}: Unit{}
    case Some{id}:
      (_,range,_) = proof
      bound_digits(quota,n,id,size,Codec.count(n,table),range,weight,wide)

def move_rank(+n: Nat,+base: Codec.Table<n>,+kept: Codec.Table<n>,+word: Word(n),+result: Maybe<&2,Nat>,+earlier: Filter.Earlier,
  exact: {result == Codec.rank(n,base,word) : Maybe<&2,Nat>},
  relation: Walk.Ranks(Codec.rank(n,base,word),earlier,Codec.rank(n,kept,word))) ->
  Walk.Ranks(result,earlier,Codec.rank(n,kept,word)):
  %Equal.sym(Maybe<&2,Nat>,result,Codec.rank(n,base,word),exact) : Walk.Ranks(_,earlier,Codec.rank(n,kept,word))
  relation

def move_encoding(+n: Nat,+table: Codec.Table<n>,+word: Word(n),+result: Maybe<&2,Nat>,
  exact: {result == Codec.rank(n,table,word) : Maybe<&2,Nat>},
  proof: Dense.Encoding(n,table,word,Codec.rank(n,table,word))) ->
  Dense.Encoding(n,table,word,result):
  %Equal.sym(Maybe<&2,Nat>,result,Codec.rank(n,table,word),exact) : Dense.Encoding(n,table,word,_)
  proof

def choose_correction(+quota: Nat,+n: Nat,+base: Codec.Table<n>,+kept: Codec.Table<n>,+word: Word(n),
  +removed: Nat,+earlier: Filter.Earlier,+result: Maybe<&2,Digits.Number>,
  ready: Rank.ValidRank(1n+quota,11n,result),
  exact: {Rank.value(1n+quota,result) == Codec.rank(n,base,word) : Maybe<&2,Nat>},
  fit: Select.FitsScalar(1n+quota,removed), observed: Observation(n,base,kept,word,removed,earlier)) ->
  Exact.Correct(1n+quota,11n,Filter.apply_correction_at(earlier,1n+quota,_ => result),Codec.rank(n,kept,word)):
  (offset,relation) = observed
  Exact.exact_correction(quota,9n,removed,result,earlier,Codec.rank(n,kept,word),ready,offset,fit,
    move_rank(n,base,kept,word,Rank.value(1n+quota,result),earlier,exact,relation))

def positive_quota(+quota: Nat, radix: {1n+quota == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}) ->
  {Nat.is_le(1n,quota) == True{} : Bool}:
  A.le_trans(1n,16n,quota,{==},A.lt_succ_le(15n,quota,Weights.radix_room(1n+quota,radix)))

def public_encode(+quota: Nat,+key: Catalog.Key,+format: Filter.Format,+removed: Nat,
  +kept: Codec.Table<Catalog.width(key)>,+word: Word(Catalog.width(key)),
  +radix: {1n+quota == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  valid: {Catalog.valid(key) == True{} : Bool}, small: Select.FitsScalar(1n+quota,removed),
  obs: Observation(Catalog.width(key),Codec.build(~Catalog.Key,~Catalog.structural,Catalog.width(key),key,[]),kept,word,removed,
    Filter.earlier_format(Catalog.width(key),format,removed,word))) ->
  Laws.Encodes(1n+quota,key,format,removed,kept,word):
  +radix_value = {1n+quota : Nat}
  +n = Catalog.width(key)
  +base = Codec.build(~Catalog.Key,~Catalog.structural,n,key,[])
  +cursor = Structural.initial(key)
  +result = Production.rank_using(~Production.mass_at,radix_value,n,cursor,word)
  +counted = Dense.board_codec_build_counted(~Catalog.Key,~Catalog.structural,n,key,[])
  +required = Decode.ready_root(radix_value,key,n,valid,{==},radix)
  +exact = Rank.codec_wide_native_rank_using_exact(~Production.mass_at,quota,11n,n,cursor,base,word,required)
  +wide = Rank.codec_wide_native_rank_using_canonical(~Production.mass_at,quota,11n,n,cursor,base,word,positive_quota(quota,radix),required)
  +size = Production.mass_at(radix_value,n,cursor)
  +bound = SelectProof.weight_using(~Production.mass_at,radix_value,11n,n,cursor,base,required)
  choose_correction(quota,n,base,kept,word,removed,Filter.earlier_format(n,format,removed,word),result,
    within_rank(quota,n,base,word,size,result,move_encoding(n,base,word,Rank.value(radix_value,result),exact,Dense.board_codec_rank_exact(n,base,word,counted)),
      bound,wide),exact,small,obs)

def Laws.codec_compiled_two_cap_encode_exact(quota,extra,word,radix):
  +key = Stats.carrier_key(2n+extra)
  +base = {1n+quota : Nat}
  +n = Catalog.width(key)
  +removed = Filter.family_mass(Filter.family_start())
  public_encode(quota,key,Filter.CountedFamily{},removed,Family.keep_table(n,Family.at_prefix(0n,extra,WNil{})),word,radix,{==},
    Decode.exclusion_fit_at(removed,base,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),radix,
      CompileProof.family_fit(Bound.codec_two_cap_root_fits_two_digits())),
    family_observation(n,extra,word,removed,{==},{==}))

def Laws.codec_compiled_mixed_cap_encode_exact(quota,extra,word,radix):
  +key = Stats.carrier_key(2n+extra)
  +base = {1n+quota : Nat}
  +n = Catalog.width(key)
  +removed = Filter.mixed_mass(Filter.mixed_start())
  public_encode(quota,key,Filter.MixedFamily{},removed,Mixed.kept_table(n,Mixed.at(0n,extra,WNil{})),word,radix,{==},
    Decode.exclusion_fit_at(removed,base,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),radix,
      CompileProof.mixed_fit(Bound.codec_mixed_cap_root_fits_two_digits())),
    mixed_observation(n,extra,word,removed,{==},{==}))

def allowed(+base: Nat,+n: Nat,table: Codec.Table<n>,+id: Digits.Number) -> Bool:
  Bool.and(Digits.valid_through_at(base,11n,id),Nat.is_lt(Values.value(base,id),Codec.count(n,table)))

def reference_result(+base: Nat,+n: Nat,+table: Codec.Table<n>,+word: Word(n),+id: Digits.Number,
  proof: Dense.Encoding(n,table,word,Some{Values.value(base,id)}),
  valid: Sub.Valid(base,11n,id)) ->
  {Decoded.expected(n,table,Values.value(base,id),allowed(base,n,table,id)) == Some{word} : Maybe<&2,Word(n)>}:
  (_,range,result) = proof
  +index = Values.value(base,id)
  +guard = allowed(base,n,table,id)
  %Equal.sym(Bool,guard,True{},
    BoolProof.and_intro(Digits.valid_through_at(base,11n,id),Nat.is_lt(index,Codec.count(n,table)),valid,range)) :
    {Decoded.expected(n,table,index,_) == Some{word} : Maybe<&2,Word(n)>}
  result

def found_index(+base: Nat,+n: Nat,+table: Codec.Table<n>,+word: Word(n),+id: Digits.Number,
  +result: Maybe<&2,Digits.Number>, exact: Exact.Correct(base,11n,result,Codec.rank(n,table,word)),
  chosen: {result == Some{id} : Maybe<&2,Digits.Number>}) ->
  Exact.Correct(base,11n,Some{id},Codec.rank(n,table,word)):
  %chosen : Exact.Correct(base,11n,_,Codec.rank(n,table,word))
  exact

def inverse_word(+base: Nat,+n: Nat,+table: Codec.Table<n>,+word: Word(n),+id: Digits.Number,
  +decoder: Maybe<&2,Word(n)>,
  checked: Exact.Correct(base,11n,Some{id},Codec.rank(n,table,word)),
  decoded: {decoder == Decoded.expected(n,table,Values.value(base,id),allowed(base,n,table,id)) : Maybe<&2,Word(n)>},
  counted: Dense.Counted(n,table)) ->
  {decoder == Some{word} : Maybe<&2,Word(n)>}:
  (exact,canonical) = checked
  +index = Values.value(base,id)
  Equal.trans(Maybe<&2,Word(n)>,decoder,Decoded.expected(n,table,index,allowed(base,n,table,id)),Some{word},decoded,
    reference_result(base,n,table,word,id,move_encoding(n,table,word,Some{index},exact,
      Dense.board_codec_rank_exact(n,table,word,counted)),canonical))

def has_board(+n: Nat, result: Maybe<&2,Word(n)>) -> Bool:
  match result:
    case None{}: False{}
    case Some{_}: True{}

def checked_selection(+base: Nat,+n: Nat,+table: Codec.Table<n>,+word: Word(n),+id: Digits.Number,
  +admitted: Bool, condition: {allowed(base,n,table,id) == admitted : Bool},
  chosen: {Decoded.expected(n,table,Values.value(base,id),admitted) == Some{word} : Maybe<&2,Word(n)>}) ->
  Sub.Valid(base,11n,id) & {Codec.select(n,table,Values.value(base,id)) == Some{word} : Maybe<&2,Word(n)>}:
  match admitted:
    case False{}:
      Empty.absurd(Sub.Valid(base,11n,id) & {Codec.select(n,table,Values.value(base,id)) == Some{word} : Maybe<&2,Word(n)>},
        A.false_true(Equal.cong(Maybe<&2,Word(n)>,Bool,has_board(n),None{},Some{word},chosen)))
    case True{}:
      (E.and_left(Digits.valid_through_at(base,11n,id),Nat.is_lt(Values.value(base,id),Codec.count(n,table)),condition),chosen)

def inverse_id(+quota: Nat,+n: Nat,+table: Codec.Table<n>,+word: Word(n),+id: Digits.Number,
  +encoder: Maybe<&2,Digits.Number>,
  checked: Exact.Correct(1n+quota,11n,encoder,Codec.rank(n,table,word)),
  selected: Sub.Valid(1n+quota,11n,id) & {Codec.select(n,table,Values.value(1n+quota,id)) == Some{word} : Maybe<&2,Word(n)>},
  counted: Dense.Counted(n,table)) ->
  {encoder == Some{id} : Maybe<&2,Digits.Number>}:
  (exact,canonical) = checked
  (valid,chosen) = selected
  +base = {1n+quota : Nat}
  +index = Values.value(base,id)
  decoded = BudgetProof.as_decoded(n,table,index,word,chosen,Dense.board_codec_select_exact(n,table,index,counted))
  Prefix.exact_index(quota,0n,id,encoder,canonical,valid,
    Equal.trans(Maybe<&2,Nat>,Rank.value(base,encoder),Codec.rank(n,table,word),Some{index},exact,
      BudgetProof.returned_rank(n,table,index,word,decoded)))

def public_inverses(+quota: Nat,+key: Catalog.Key,+format: Filter.Format,+removed: Nat,
  +table: Codec.Table<Catalog.width(key)>,+counted: Dense.Counted(Catalog.width(key),table),
  encode: @+word: Word(Catalog.width(key)) -> Laws.Encodes(1n+quota,key,format,removed,table,word),
  decode: @+id: Digits.Number -> Decoded.Decodes(1n+quota,key,format,removed,table,id),
  reencode: @+word: Word(Catalog.width(key)) -> Laws.Encodes(1n+quota,key,format,removed,table,word),
  redecode: @+id: Digits.Number -> Decoded.Decodes(1n+quota,key,format,removed,table,id)) ->
  Laws.Inverse(1n+quota,key,Compile.plan_at(1n+quota,key,format,removed)):
  +base = {1n+quota : Nat}
  +n = Catalog.width(key)
  +plan = Compile.plan_at(base,key,format,removed)
  (+word => +id => chosen => inverse_word(base,n,table,word,id,Filter.decode_at(base,key,plan,id),
      found_index(base,n,table,word,id,Filter.encode_at(base,key,plan,word),encode(word),chosen),decode(id),counted),
    +word => +id => chosen =>
      inverse_id(quota,n,table,word,id,Filter.encode_at(base,key,plan,word),reencode(word),
        checked_selection(base,n,table,word,id,allowed(base,n,table,id),{==},
          Equal.trans(Maybe<&2,Word(n)>,Decoded.expected(n,table,Values.value(base,id),allowed(base,n,table,id)),Filter.decode_at(base,key,plan,id),Some{word},
            Equal.sym(Maybe<&2,Word(n)>,Filter.decode_at(base,key,plan,id),Decoded.expected(n,table,Values.value(base,id),allowed(base,n,table,id)),redecode(id)),chosen)),
        counted))

def Laws.codec_compiled_two_cap_native_inverse(quota,extra,radix):
  +key = Stats.carrier_key(2n+extra)
  +n = Catalog.width(key)
  +state = Family.at_prefix(0n,extra,WNil{})
  public_inverses(quota,key,Filter.CountedFamily{},Filter.family_mass(Filter.family_start()),Family.keep_table(n,state),
    FamilyProof.counted_retained(n,state),
    word => Laws.codec_compiled_two_cap_encode_exact(quota,extra,word,radix),
    id => Decoded.codec_compiled_two_cap_decode_exact(quota,extra,id,radix),
    word => Laws.codec_compiled_two_cap_encode_exact(quota,extra,word,radix),
    id => Decoded.codec_compiled_two_cap_decode_exact(quota,extra,id,radix))

def Laws.codec_compiled_mixed_cap_native_inverse(quota,extra,radix):
  +key = Stats.carrier_key(2n+extra)
  +n = Catalog.width(key)
  +state = Mixed.at(0n,extra,WNil{})
  public_inverses(quota,key,Filter.MixedFamily{},Filter.mixed_mass(Filter.mixed_start()),Mixed.kept_table(n,state),
    MixedProof.counted(n,state),
    word => Laws.codec_compiled_mixed_cap_encode_exact(quota,extra,word,radix),
    id => Decoded.codec_compiled_mixed_cap_decode_exact(quota,extra,id,radix),
    word => Laws.codec_compiled_mixed_cap_encode_exact(quota,extra,word,radix),
    id => Decoded.codec_compiled_mixed_cap_decode_exact(quota,extra,id,radix))
