import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Production
import ./Arithmetic.bend as A
import ./BoardCodec.bend as RefProof
import ./BoardCodecLaws.bend as Ref
import ./CodecCatalogShort.bend as Cursor
import ./CodecCatalogShortLaws.bend as Tree
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigitsLaws.bend as Values
import ./CodecPublicPrefix.bend as PrefixProof
import ./CodecPublicPrefixLaws.bend as Prefix
import ./CodecPublicPrefixReadyLaws.bend as Laws
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecResidualReady.bend as ReadyProof
import ./CodecResidualReadyLaws.bend as Ready
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofDenseBudget.bend as BudgetProof
import ./CodecRoofDenseBudgetLaws.bend as Budget
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecRowSweepLiveColumns.bend as LiveProof
import ./CodecWideRank.bend as RankProof
import ./CodecWideRankLaws.bend as Rank
import ./CodecWideSelect.bend as SelectProof
import ./CodecWideSelectLaws.bend as Wide
import ./CodecWordPopulationLaws.bend as Words

def append_bit(prefix: +List<Bool>,bit: Bool) -> +List<Bool>:
  List.append(&2,Bool,prefix,[bit])

def next_fits(+key: Catalog.Key,+prefix: +List<Bool>,+left: Nat,+bit: Bool,
  fits: {Nat.add(List.length(&2,Bool,prefix),1n+left) == Catalog.width(key) : Nat}) ->
  {Nat.add(List.length(&2,Bool,append_bit(prefix,bit)),left) == Catalog.width(key) : Nat}:
  +size = List.length(&2,Bool,prefix)
  +before = Nat.add(List.length(&2,Bool,append_bit(prefix,bit)),left)
  +between = Nat.add(Nat.add(size,1n),left)
  +after = Nat.add(size,1n+left)
  Equal.trans(Nat,before,between,Catalog.width(key),
    Equal.cong(Nat,Nat,n => Nat.add(n,left),List.length(&2,Bool,append_bit(prefix,bit)),Nat.add(size,1n),LiveProof.append_width(prefix,[bit])),
    Equal.trans(Nat,between,after,Catalog.width(key),A.add_assoc(size,1n,left),fits))

def next_state(+key: Catalog.Key,+prefix: +List<Bool>,+left: Nat,+bit: Bool,
  +fits: {Nat.add(List.length(&2,Bool,prefix),1n+left) == Catalog.width(key) : Nat}) ->
  {Native.reached(key,append_bit(prefix,bit)) == Residual.step(Residual.rules(key),left,Native.reached(key,prefix),bit) : Residual.State}:
  +rules = Residual.rules(key)
  +start : Sweep.Cursor = Sweep.Cursor{rules,Residual.initial(key)}
  +parent = Route.grow(prefix,Words.Root{})
  +before = Route.state(parent,1n+left,start)
  +matched : Sweep.Cursor = Sweep.Cursor{rules,Native.reached(key,prefix)}
  +next = append_bit(prefix,bit)
  +child = Route.grow(next,Words.Root{})
  +branch : Words.Route = Words.Branch{bit,parent}
  +actual : Sweep.Cursor = Sweep.Cursor{rules,Native.reached(key,next)}
  +at = Route.state(child,left,start)
  +target = Sweep.step(left,matched,bit)
  Equal.cong(Sweep.Cursor,Residual.State,Columns.fields,actual,target,
    Equal.trans(Sweep.Cursor,actual,at,target,Cursor.cursor_at(key,next,left,Cursor.route_width(key,next,left,next_fits(key,prefix,left,bit,fits))),
      Equal.trans(Sweep.Cursor,at,Sweep.step(left,before,bit),target,
        Equal.cong(Words.Route,Sweep.Cursor,path => Route.state(path,left,start),child,branch,
          Route.codec_roof_route_appended_bit(prefix,Words.Root{},bit)),
        Equal.cong(Sweep.Cursor,Sweep.Cursor,c => Sweep.step(left,c,bit),before,matched,
          Equal.sym(Sweep.Cursor,matched,before,Cursor.cursor_at(key,prefix,1n+left,Cursor.route_width(key,prefix,1n+left,fits)))))))

def weight_at(+n: Nat,+base: Nat,+key: Catalog.Key,+prefix: +List<Bool>,
  ready: Prefix.Weight(base,key,prefix,n),
  count: {Prefix.Count(key,prefix,n) == Residual.mass(n,Residual.rules(key),Native.reached(key,prefix)) : Nat}) ->
  Wide.Weight(base,11n,Production.mass_at(base,n,Sweep.Cursor{Residual.rules(key),Native.reached(key,prefix)}),Residual.mass(n,Residual.rules(key),Native.reached(key,prefix))):
  +rules = Residual.rules(key)
  +state = Native.reached(key,prefix)
  +observed = Production.count_at(base,rules,n,state)
  +expected = Production.mass_at(base,n,Sweep.Cursor{rules,state})
  +total = Residual.mass(n,rules,state)
  +wanted = Prefix.Count(key,prefix,n)
  ReadyProof.move_number(base,11n,observed,expected,total,
    {==},
    ReadyProof.move_weight(base,11n,observed,wanted,total,count,ready))

def node_weight(+n: Nat,+base: Nat,+key: Catalog.Key,+prefix: +List<Bool>,
  +valid: {Catalog.valid(key) == True{} : Bool},
  +fits: {Nat.add(List.length(&2,Bool,prefix),n) == Catalog.width(key) : Nat},
  small: {Nat.is_le(n,47n) == True{} : Bool},
  +radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  roomy: {Nat.is_lt(16n,base) == True{} : Bool}) ->
  Wide.Weight(base,11n,Production.mass_at(base,n,Sweep.Cursor{Residual.rules(key),Native.reached(key,prefix)}),Residual.mass(n,Residual.rules(key),Native.reached(key,prefix))):
  +residual = Residual.mass(n,Residual.rules(key),Native.reached(key,prefix))
  +target = Prefix.Count(key,prefix,n)
  weight_at(n,base,key,prefix,PrefixProof.bounded(base,key,prefix,n,valid,fits,small,radix,roomy),
    Equal.sym(Nat,residual,target,Cursor.catalog_mass(key,prefix,n,Cursor.route_width(key,prefix,n,fits),valid)))

def use_child(+base: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+n: Nat,+bit: Bool,
  fits: {Nat.add(List.length(&2,Bool,prefix),1n+n) == Catalog.width(key) : Nat},
  proof: Ready.Counts_using(~Production.mass_at,base,11n,n,Residual.rules(key),Native.reached(key,append_bit(prefix,bit)))) ->
  Ready.Counts_using(~Production.mass_at,base,11n,n,Residual.rules(key),Residual.step(Residual.rules(key),n,Native.reached(key,prefix),bit)):
  %next_state(key,prefix,n,bit,fits) : Ready.Counts_using(~Production.mass_at,base,11n,n,Residual.rules(key),_)
  proof

def leaf(+base: Nat,+key: Catalog.Key,+prefix: +List<Bool>,
  ready: Wide.Weight(base,11n,Production.mass_at(base,0n,Sweep.Cursor{Residual.rules(key),Native.reached(key,prefix)}),Residual.mass(0n,Residual.rules(key),Native.reached(key,prefix)))) ->
  Ready.Counts_using(~Production.mass_at,base,11n,0n,Residual.rules(key),Native.reached(key,prefix)):
  (value,canon) = ready
  (value,canon)

def counts(+base: Nat,+n: Nat,+key: Catalog.Key,+prefix: +List<Bool>,
  +valid: {Catalog.valid(key) == True{} : Bool},
  +fits: {Nat.add(List.length(&2,Bool,prefix),n) == Catalog.width(key) : Nat},
  +small: {Nat.is_le(n,47n) == True{} : Bool},
  +radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  +roomy: {Nat.is_lt(16n,base) == True{} : Bool}) ->
  Ready.Counts_using(~Production.mass_at,base,11n,n,Residual.rules(key),Native.reached(key,prefix)):
  match n:
    case 0n: leaf(base,key,prefix,node_weight(0n,base,key,prefix,valid,fits,small,radix,roomy))
    case 1n++k:
      +child_ok = A.le_trans(k,1n+k,47n,A.le_step(k,k,A.le_refl(k)),small)
      (node_weight(1n+k,base,key,prefix,valid,fits,small,radix,roomy),
        use_child(base,key,prefix,k,False{},fits,counts(base,k,key,append_bit(prefix,False{}),valid,
          next_fits(key,prefix,k,False{},fits),child_ok,radix,roomy)),
        use_child(base,key,prefix,k,True{},fits,counts(base,k,key,append_bit(prefix,True{}),valid,
          next_fits(key,prefix,k,True{},fits),child_ok,radix,roomy)))

def ready_at(+base: Nat,+n: Nat,+key: Catalog.Key,+prefix: +List<Bool>,
  +valid: {Catalog.valid(key) == True{} : Bool},
  +fits: {Nat.add(List.length(&2,Bool,prefix),n) == Catalog.width(key) : Nat},
  small: {Nat.is_le(n,47n) == True{} : Bool},
  radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  roomy: {Nat.is_lt(16n,base) == True{} : Bool}) ->
  Wide.Ready_using(~Production.mass_at,base,11n,n,Sweep.Cursor{Residual.rules(key),Native.reached(key,prefix)},
    Codec.build(~Catalog.Key,~Catalog.structural,n,key,Words.seen(Route.grow(prefix,Words.Root{})))):
  %Tree.codec_residual_catalog_raw_prefix_tree(key,prefix,n,valid,fits) :
    Wide.Ready_using(~Production.mass_at,base,11n,n,Sweep.Cursor{Residual.rules(key),Native.reached(key,prefix)},_)
  Ready.codec_residual_counts_using_ready(~Production.mass_at,base,11n,n,Residual.rules(key),Native.reached(key,prefix),
    counts(base,n,key,prefix,valid,fits,small,radix,roomy))


def radix_room(+base: Nat, radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}) ->
  {Nat.is_lt(16n,base) == True{} : Bool}:
  %Equal.sym(Nat,base,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),radix) : {Nat.is_lt(16n,_) == True{} : Bool}
  {==}

def Laws.codec_row_sweep_public_scalar_suffix_rank(quota,n,key,prefix,word,valid,fits,small,radix):
  Rank.codec_wide_native_rank_using_exact(~Production.mass_at,quota,11n,n,Laws.cursor(key,prefix),Laws.table(n,key,prefix),word,
    ready_at(1n+quota,n,key,prefix,valid,fits,small,radix,radix_room(1n+quota,radix)))

def Laws.codec_row_sweep_public_scalar_suffix_select(quota,n,key,prefix,id,valid,fits,small,radix,canonical):
  Wide.codec_wide_select_using_exact(~Production.mass_at,quota,11n,n,Laws.cursor(key,prefix),Laws.table(n,key,prefix),id,
    ready_at(1n+quota,n,key,prefix,valid,fits,small,radix,radix_room(1n+quota,radix)),canonical)

def found_rank(+base: Nat,+n: Nat,+id: Digits.Number,+result: Maybe<&2,Digits.Number>,
  same: {result == Some{id} : Maybe<&2,Digits.Number>},
  valid: Rank.ValidRank(base,Nat.add(n,11n),result)) -> Sub.Valid(base,Nat.add(n,11n),id):
  %same : Rank.ValidRank(base,Nat.add(n,11n),_)
  valid

def finish(+quota: Nat,+n: Nat,+table: Codec.Table<n>,+word: Word(n),+id: Digits.Number,+number: Digits.Number,
  -selected: Maybe<&2,Word(n)>,
  verdict: Ref.Encoding(n,table,word,Some{Values.value(1n+quota,id)}),
  weight: Wide.Weight(1n+quota,11n,number,Codec.count(n,table)),
  wide: Sub.Valid(1n+quota,Nat.add(n,11n),id),
  select: Sub.Valid(1n+quota,11n,id) ->
    {selected == Codec.select(n,table,Values.value(1n+quota,id)) : Maybe<&2,Word(n)>}) ->
  {selected == Some{word} : Maybe<&2,Word(n)>}:
  (_,in_range,decoded) = verdict
  (exact,bound) = weight
  +base : Nat = 1n+quota
  +index = Values.value(base,id)
  +upper = Codec.count(n,table)
  +below = A.le_trans(index,1n+index,upper,A.le_step(index,index,A.le_refl(index)),A.lt_succ_le(index,upper,in_range))
  bounded = Budget.codec_digits_budget_by_value(quota,11n,n,id,number,wide,bound,
    A.le_right(index,upper,Values.value(base,number),Equal.sym(Nat,Values.value(base,number),upper,exact),below))
  Equal.trans(Maybe<&2,Word(n)>,selected,Codec.select(n,table,index),Some{word},select(bounded),decoded)

def get_nat(rank: Maybe<&2,Nat>) -> Nat:
  match rank:
    case None{}: 0n
    case Some{id}: id

def has_nat(rank: Maybe<&2,Nat>) -> Bool:
  match rank:
    case None{}: False{}
    case Some{_}: True{}

def exact_index(+quota: Nat,+n: Nat,+id: Digits.Number,result: Maybe<&2,Digits.Number>,
  wide: Rank.ValidRank(1n+quota,Nat.add(n,11n),result),
  +id_ok: Sub.Valid(1n+quota,11n,id),
  exact: {Rank.value(1n+quota,result) == Some{Values.value(1n+quota,id)} : Maybe<&2,Nat>}) ->
  {result == Some{id} : Maybe<&2,Digits.Number>}:
  match result:
    case None{}:
      Empty.absurd({None{} == Some{id} : Maybe<&2,Digits.Number>},A.false_true(
        Equal.cong(Maybe<&2,Nat>,Bool,has_nat,None{},Some{Values.value(1n+quota,id)},exact)))
    case Some{+got}:
      +base : Nat = 1n+quota
      +value = Values.value(base,got)
      +expected = Values.value(base,id)
      +same = Equal.cong(Maybe<&2,Nat>,Nat,get_nat,Some{value},Some{expected},exact)
      +bound = A.le_right(value,value,expected,same,A.le_refl(value))
      fit = Budget.codec_digits_budget_by_value(quota,11n,n,got,id,wide,id_ok,bound)
      Equal.cong(Digits.Number,Maybe<&2,Digits.Number>,x => Some{x},got,id,BudgetProof.same_digits(quota,got,id,fit,id_ok,same))


def round_trip_word(~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number,+quota: Nat,+n: Nat,
  +cursor: Sweep.Cursor,+table: Codec.Table<n>,+word: Word(n),+id: Digits.Number,
  +ready: Wide.Ready_using(~weight,1n+quota,11n,n,cursor,table),counted: Ref.Counted(n,table),
  positive: {Nat.is_le(1n,quota) == True{} : Bool},
  +found: {Production.rank_using(~weight,1n+quota,n,cursor,word) == Some{id} : Maybe<&2,Digits.Number>}) ->
  {Production.select_using(~weight,1n+quota,n,cursor,id) == Some{word} : Maybe<&2,Word(n)>}:
  +base : Nat = 1n+quota
  +run = Production.rank_using(~weight,base,n,cursor,word)
  +index = Values.value(base,id)
  +rank = Codec.rank(n,table,word)
  +ranks = Rank.codec_wide_native_rank_using_exact(~weight,quota,11n,n,cursor,table,word,ready)
  same = Equal.trans(Maybe<&2,Nat>,rank,Rank.value(base,run),Some{index},
    Equal.sym(Maybe<&2,Nat>,Rank.value(base,run),rank,ranks),
    Equal.cong(Maybe<&2,Digits.Number>,Maybe<&2,Nat>,Rank.value(base),run,Some{id},found))
  finish(quota,n,table,word,id,weight(base,n,cursor),Production.select_using(~weight,base,n,cursor,id),
    BudgetProof.fit_rank(n,table,word,index,same,Ref.board_codec_rank_exact(n,table,word,counted)),
    SelectProof.weight_using(~weight,base,11n,n,cursor,table,ready),
    found_rank(base,n,id,run,found,Rank.codec_wide_native_rank_using_canonical(~weight,quota,11n,n,cursor,table,word,positive,ready)),
    bounded => Wide.codec_wide_select_using_exact(~weight,quota,11n,n,cursor,table,id,ready,bounded))

def round_trip_id(~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number,+quota: Nat,+n: Nat,
  +cursor: Sweep.Cursor,+table: Codec.Table<n>,+word: Word(n),+id: Digits.Number,
  +ready: Wide.Ready_using(~weight,1n+quota,11n,n,cursor,table),counted: Ref.Counted(n,table),
  positive: {Nat.is_le(1n,quota) == True{} : Bool},
  +id_ok: Sub.Valid(1n+quota,11n,id),
  found: {Production.select_using(~weight,1n+quota,n,cursor,id) == Some{word} : Maybe<&2,Word(n)>}) ->
  {Production.rank_using(~weight,1n+quota,n,cursor,word) == Some{id} : Maybe<&2,Digits.Number>}:
  +base : Nat = 1n+quota
  +index = Values.value(base,id)
  +selected = Codec.select(n,table,index)
  +native = Production.select_using(~weight,base,n,cursor,id)
  exact_select = Wide.codec_wide_select_using_exact(~weight,quota,11n,n,cursor,table,id,ready,id_ok)
  ref_select = Equal.trans(Maybe<&2,Word(n)>,selected,native,Some{word},
    Equal.sym(Maybe<&2,Word(n)>,native,selected,exact_select),found)
  +rank = Production.rank_using(~weight,base,n,cursor,word)
  rank_eq = Equal.trans(Maybe<&2,Nat>,Rank.value(base,rank),Codec.rank(n,table,word),Some{index},
    Rank.codec_wide_native_rank_using_exact(~weight,quota,11n,n,cursor,table,word,ready),
    BudgetProof.returned_rank(n,table,index,word,
      BudgetProof.as_decoded(n,table,index,word,ref_select,Ref.board_codec_select_exact(n,table,index,counted))))
  exact_index(quota,n,id,rank,
    Rank.codec_wide_native_rank_using_canonical(~weight,quota,11n,n,cursor,table,word,positive,ready),id_ok,rank_eq)

def counted_at(+n: Nat,key: Catalog.Key,prefix: +List<Bool>) -> Ref.Counted(n,Laws.table(n,key,prefix)):
  Ref.board_codec_build_counted(~Catalog.Key,~Catalog.structural,n,key,Words.seen(Route.grow(prefix,Words.Root{})))

def Laws.codec_row_sweep_public_scalar_suffix_round_trip_word(quota,n,key,prefix,word,id,valid,fits,small,radix,positive,ranked):
  round_trip_word(~Production.mass_at,quota,n,Laws.cursor(key,prefix),Laws.table(n,key,prefix),word,id,
    ready_at(1n+quota,n,key,prefix,valid,fits,small,radix,radix_room(1n+quota,radix)),
    counted_at(n,key,prefix),positive,ranked)

def Laws.codec_row_sweep_public_scalar_suffix_round_trip_id(quota,n,key,prefix,word,id,valid,fits,small,radix,positive,id_ok,selected):
  round_trip_id(~Production.mass_at,quota,n,Laws.cursor(key,prefix),Laws.table(n,key,prefix),word,id,
    ready_at(1n+quota,n,key,prefix,valid,fits,small,radix,radix_room(1n+quota,radix)),
    counted_at(n,key,prefix),positive,id_ok,selected)
