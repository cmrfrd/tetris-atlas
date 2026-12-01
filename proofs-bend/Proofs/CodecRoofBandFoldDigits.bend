import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecArrayUpdate.bend as View
import ./CodecArrayAllLaws.bend as All
import ./CodecDigitsLaws.bend as Values
import ./CodecWideSelectLaws.bend as Wide
import ./Arithmetic.bend as A
import ./CodecArrayAll.bend as ArrayProof
import ./CodecRoofDenseBudget.bend as BudgetProof
import ./CodecRoofDenseBudgetLaws.bend as Limit
import ./CodecRoofBandDigits.bend as DigitProof
import ./CodecRoofBandDigitsLaws.bend as Normal
import ./CodecRoofBandFoldDigitsLaws.bend as Laws
import ./CodecRoofLowerDigitsLaws.bend as Lower
import ./CodecRoofLowerDigits.bend as LowerProof
import ./CodecRoofBandSum.bend as Read
import ./CodecRoofBandSumLaws.bend as Sum

def carry(~T: Type,+base: Nat,-cache: T,-actual: T & Digits.Number,-next: T & Digits.Number,
  same: {actual == next : T & Digits.Number},checked: Laws.Fold(~T,base,cache,next)) ->
  Laws.Fold(~T,base,cache,actual):
  (+number,(known,ready)) = checked
  (number,(Equal.trans(T & Digits.Number,actual,next,(cache,number),same,known),ready))

def coefficient_ok(~base: Nat,+tree: View.Tree<Digits.Number>,+index: Nat,coefficients: All.All(~Digits.Number,~Normal.Normal,base,View.build(Digits.Number,tree))) ->
  Normal.Normal(base,Sum.coefficient(tree,index)):
  All.codec_array_all_read(~Digits.Number,~Normal.Normal,View.build(Digits.Number,tree),base,U32.from_nat(index),
    Sum.coefficient(tree,index),coefficients,Read.read_exact(tree,index))

def read_cells(~base: Nat,~deposit: Laws.Deposit(~base),+tree: View.Tree<Digits.Number>,+coefficients: All.All(~Digits.Number,~Normal.Normal,base,View.build(Digits.Number,tree)),
  left: Nat,+index: Nat,+need: Nat,+cells: Nat,+modulus: Nat,+prior: Digits.Number,prior_ok: Normal.Normal(base,prior)) ->
  Laws.Fold(~Array<Digits.Number>,base,View.build(Digits.Number,tree),
    Count.total(left,index,need,cells,modulus,Array.get(Digits.Number,View.build(Digits.Number,tree),U32.from_nat(index)),prior)):
  match left:
    case 0n:
      -table = View.build(Digits.Number,tree)
      +amount = Sum.coefficient(tree,index)
      +pass = Count.accept_segment(index,need,cells,modulus)
      +step = Count.finish_one_at(pass,Digits.lower_quota(),Digits.upper_quota(),amount,prior)
      carry(~Array<Digits.Number>,base,table,Count.total(0n,index,need,cells,modulus,Array.get(Digits.Number,table,U32.from_nat(index)),prior),
        (table,step),
        Equal.cong(Array<Digits.Number> & Digits.Number,Array<Digits.Number> & Digits.Number,
          entry => Count.total(0n,index,need,cells,modulus,entry,prior),Array.get(Digits.Number,table,U32.from_nat(index)),(table,amount),Read.read_exact(tree,index)),
        (step,({==},deposit(pass,prior,amount,prior_ok,coefficient_ok(~base,tree,index,coefficients)))))
    case 1n++k:
      -table = View.build(Digits.Number,tree)
      +amount = Sum.coefficient(tree,index)
      +pass = Count.accept_segment(index,need,cells,modulus)
      +step = Count.finish_one_at(pass,Digits.lower_quota(),Digits.upper_quota(),amount,prior)
      +next : Nat = 1n+index
      carry(~Array<Digits.Number>,base,table,Count.total(left,index,need,cells,modulus,Array.get(Digits.Number,table,U32.from_nat(index)),prior),
        Count.total(k,next,need,cells,modulus,Array.get(Digits.Number,table,U32.from_nat(next)),step),
        Equal.cong(Array<Digits.Number> & Digits.Number,Array<Digits.Number> & Digits.Number,
          entry => Count.total(left,index,need,cells,modulus,entry,prior),Array.get(Digits.Number,table,U32.from_nat(index)),(table,amount),Read.read_exact(tree,index)),
        read_cells(~base,~deposit,tree,coefficients,k,next,need,cells,modulus,step,deposit(pass,prior,amount,prior_ok,coefficient_ok(~base,tree,index,coefficients))))

def keep(~base: Nat,+area: Nat,+cap: Nat,+modulus: Nat,+tree: View.Tree<Digits.Number>,-got: Array<Digits.Number> & Digits.Number,
  proof: Laws.Fold(~Array<Digits.Number>,base,View.build(Digits.Number,tree),got)) ->
  Laws.Fold(~Band.Cache,base,Sum.cache(Sum.Domain{area,cap,modulus,tree}),Band.keep_cache(area,cap,modulus,got)):
  (+value,(same,ready)) = proof
  (value,(Equal.cong(Array<Digits.Number> & Digits.Number,Band.Cache & Digits.Number,Band.keep_cache(area,cap,modulus),got,
    (View.build(Digits.Number,tree),value),same),ready))

def weight_hit(+area: Nat,+cap: Nat,+modulus: Nat,+holes: Nat,+cells: Nat,-table: Array<Digits.Number>) ->
  {Band.weight_if(True{},area,cap,modulus,holes,cells,table) ==
    Band.keep_cache(area,cap,modulus,Count.total(Nat.sub(area,Band.required_lower(area,cap,holes)),
      Band.required_lower(area,cap,holes),Band.required_lower(area,cap,holes),cells,modulus,
      Array.get(Digits.Number,table,U32.from_nat(Band.required_lower(area,cap,holes))),Digits.NumberZero{})) : Band.Cache & Digits.Number}:
  {==}

def weight_call(+area: Nat,+cap: Nat,+modulus: Nat,+holes: Nat,+cells: Nat,-table: Array<Digits.Number>) ->
  {Band.weight(Band.Cache{area,cap,modulus,table},holes,cells) ==
    Band.weight_if(Nat.is_le(holes,cap),area,cap,modulus,holes,cells,table) : Band.Cache & Digits.Number}:
  {==}

def weight_case(~base: Nat,~deposit: Laws.Deposit(~base),+tree: View.Tree<Digits.Number>,+coefficients: All.All(~Digits.Number,~Normal.Normal,base,View.build(Digits.Number,tree)),
  pass: Bool,+area: Nat,+cap: Nat,+modulus: Nat,+holes: Nat,+cells: Nat) ->
  Laws.Fold(~Band.Cache,base,Sum.cache(Sum.Domain{area,cap,modulus,tree}),Band.weight_if(pass,area,cap,modulus,holes,cells,View.build(Digits.Number,tree))):
  match pass:
    case False{}: (Digits.NumberZero{},({==},(0n,{==})))
    case True{}:
      +need = Band.required_lower(area,cap,holes)
      +left = Nat.sub(area,need)
      -table = View.build(Digits.Number,tree)
      -got = Count.total(left,need,need,cells,modulus,Array.get(Digits.Number,table,U32.from_nat(need)),Digits.NumberZero{})
      carry(~Band.Cache,base,Sum.cache(Sum.Domain{area,cap,modulus,tree}),Band.weight_if(True{},area,cap,modulus,holes,cells,table),
        Band.keep_cache(area,cap,modulus,got),weight_hit(area,cap,modulus,holes,cells,table),
        keep(~base,area,cap,modulus,tree,got,read_cells(~base,~deposit,tree,coefficients,left,need,need,cells,modulus,Digits.NumberZero{},(0n,{==}))))

def Laws.codec_roof_band_weight_normal(base,deposit,tree,coefficients,area,cap,modulus,holes,cells):
  -table = View.build(Digits.Number,tree)
  -cache = Sum.cache(Sum.Domain{area,cap,modulus,tree})
  +accepted = Nat.is_le(holes,cap)
  carry(~Band.Cache,base,cache,Band.weight(cache,holes,cells),Band.weight_if(accepted,area,cap,modulus,holes,cells,table),
    weight_call(area,cap,modulus,holes,cells,table),weight_case(~base,~deposit,tree,coefficients,accepted,area,cap,modulus,holes,cells))

def term(~base: Nat,~step: Digits.Number -> Digits.Number -> Digits.Number -> Digits.Number,~combine: Laws.Combine(~base,~step),
  +domain: Sum.Domain,+holes: Nat,+cells: Nat,+ways: Digits.Number,+tail: +List<Band.Upper>,+prior: Digits.Number,
  prior_ok: Normal.Normal(base,prior),ways_ok: Normal.Normal(base,ways),
  weighed: Laws.Fold(~Band.Cache,base,Sum.cache(domain),Band.weight(Sum.cache(domain),holes,cells)),
  resume: @+count: Digits.Number -> Normal.Normal(base,count) ->
    Laws.Fold(~Band.Cache,base,Sum.cache(domain),Band.sum_with(~step,tail,Sum.cache(domain),count))) ->
  Laws.Fold(~Band.Cache,base,Sum.cache(domain),Band.sum_with(~step,Con{Band.Upper{holes,cells,ways},tail},Sum.cache(domain),prior)):
  (+value,(same,ready)) = weighed
  -cache = Sum.cache(domain)
  +after = step(prior,ways,value)
  carry(~Band.Cache,base,cache,Band.sum_with(~step,Con{Band.Upper{holes,cells,ways},tail},cache,prior),Band.sum_with(~step,tail,cache,after),
    Equal.cong(Band.Cache & Digits.Number,Band.Cache & Digits.Number,
      input => Band.combine_term(~step,input,ways,prior,next => count => Band.sum_with(~step,tail,next,count)),
      Band.weight(cache,holes,cells),(cache,value),same),
    resume(after,combine(prior,ways,value,prior_ok,ways_ok,ready)))

def fold(~base: Nat,~step: Digits.Number -> Digits.Number -> Digits.Number -> Digits.Number,~combine: Laws.Combine(~base,~step),
  ~deposit: Laws.Deposit(~base),+tree: View.Tree<Digits.Number>,+coefficients: All.All(~Digits.Number,~Normal.Normal,base,View.build(Digits.Number,tree)),
  +area: Nat,+cap: Nat,+modulus: Nat,items: +List<Band.Upper>,+initial: Digits.Number,terms_ok: Laws.Terms(base,items),initial_ok: Normal.Normal(base,initial)) ->
  Laws.Fold(~Band.Cache,base,Sum.cache(Sum.Domain{area,cap,modulus,tree}),
    Band.sum_with(~step,items,Sum.cache(Sum.Domain{area,cap,modulus,tree}),initial)):
  match items:
    case Nil{}: (initial,({==},initial_ok))
    case Con{Band.Upper{+holes,+cells,+ways},+tail}:
      (head_ok,rest_ok) = terms_ok
      term(~base,~step,~combine,Sum.Domain{area,cap,modulus,tree},holes,cells,ways,tail,initial,initial_ok,head_ok,
        Laws.codec_roof_band_weight_normal(~base,~deposit,tree,coefficients,area,cap,modulus,holes,cells),
        +count => ready => fold(~base,~step,~combine,~deposit,tree,coefficients,area,cap,modulus,tail,count,rest_ok,ready))

def deposit_fixed(~room: {Nat.is_le(2048n,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())) == True{} : Bool}) ->
  Laws.Deposit(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())):
  pass => prior => amount => prior_ok => amount_ok =>
    Normal.codec_roof_band_deposit_normal(Digits.lower_quota(),Digits.upper_quota(),pass,prior,amount,DigitProof.enough(Digits.lower_quota(),Digits.upper_quota(),room),prior_ok,amount_ok)

def combine_fixed(~room: {Nat.is_le(2048n,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())) == True{} : Bool}) ->
  Laws.Combine(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    ~(prior => ways => weight => Band.accumulate_at(Digits.lower_quota(),Digits.upper_quota(),prior,ways,weight))):
  prior => ways => weight => prior_ok => ways_ok => weight_ok =>
    Normal.codec_roof_band_accumulate_normal(Digits.lower_quota(),Digits.upper_quota(),prior,ways,weight,room,prior_ok,ways_ok,weight_ok)

def sum_call(+items: +List<Band.Upper>,-cache: Band.Cache,+initial: Digits.Number) ->
  {Band.sum(items,cache,initial) ==
    Band.sum_with(~(prior => ways => weight => Band.accumulate_at(Digits.lower_quota(),Digits.upper_quota(),prior,ways,weight)),
      items,cache,initial) : Band.Cache & Digits.Number}:
  {==}

def native_room() -> {Nat.is_le(2048n,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())) == True{} : Bool}:
  {==}

def Laws.codec_roof_band_sum_normal(tree,coefficients,area,cap,modulus,items,initial,terms_ok,initial_ok):
  -cache = Sum.cache(Sum.Domain{area,cap,modulus,tree})
  -opened = Band.sum_with(~(prior => ways => weight => Band.accumulate_at(Digits.lower_quota(),Digits.upper_quota(),prior,ways,weight)),items,cache,initial)
  carry(~Band.Cache,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),cache,Band.sum(items,cache,initial),opened,
    sum_call(items,cache,initial),
    fold(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
      ~(prior => ways => weight => Band.accumulate_at(Digits.lower_quota(),Digits.upper_quota(),prior,ways,weight)),
      ~combine_fixed(~native_room()),~deposit_fixed(~native_room()),tree,coefficients,area,cap,modulus,items,initial,terms_ok,initial_ok))

def finish(+base: Nat,-cache: Band.Cache,-out: Band.Cache & Digits.Number,+work: Nat,+peak: Merge.Sizes,
  checked: Laws.Fold(~Band.Cache,base,cache,out)) ->
  Laws.Output(base,Bound.result(Merge.finish_count(out,work,peak))):
  (+number,(same,normal)) = checked
  %Equal.sym(Band.Cache & Digits.Number,out,(cache,number),same) : Laws.Output(base,Bound.result(Merge.finish_count(_,work,peak)))
  normal

def joined(+base: Nat,-cache: Band.Cache,spectrum: Merge.Spectrum,+fuel: Nat,ready: Laws.Ready(base,spectrum),
  compute: @+items: +List<Band.Upper> -> Laws.Terms(base,items) -> Laws.Fold(~Band.Cache,base,cache,Band.sum(items,cache,Digits.NumberZero{}))) ->
  Laws.Output(base,Bound.result(Merge.join_count(spectrum,cache,fuel))):
  match spectrum:
    case Merge.Cutoff{_,_}: Unit{}
    case Merge.Closed{+items,+remaining,+peak}:
      finish(base,cache,Band.sum(items,cache,Digits.NumberZero{}),Nat.sub(fuel,remaining),peak,compute(items,ready))

def Laws.codec_roof_join_count_normal(tree,coefficients,area,cap,modulus,spectrum,fuel,ready):
  -cache = Sum.cache(Sum.Domain{area,cap,modulus,tree})
  joined(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),cache,spectrum,fuel,ready,
    +items => terms_ok => Laws.codec_roof_band_sum_normal(tree,coefficients,area,cap,modulus,items,Digits.NumberZero{},terms_ok,(0n,{==})))

def cached_coefficients(+base: Nat,+area: Nat,+cap: Nat,+modulus: Nat,-table: Array<Digits.Number>,
  lower: Lower.Cache(~base,Some{Band.Cache{area,cap,modulus,table}})) ->
  All.All(~Digits.Number,~Normal.Normal,base,table):
  lower

def transport_output(+base: Nat,-from: Merge.Report,-to: Merge.Report,
  same: {from == to : Merge.Report},ready: Laws.Output(base,Bound.result(from))) ->
  Laws.Output(base,Bound.result(to)):
  %same : Laws.Output(base,Bound.result(_))
  ready

def restored_cache(+area: Nat,+cap: Nat,+modulus: Nat,+tree: View.Tree<Digits.Number>,-table: Array<Digits.Number>,
  same: {View.build(Digits.Number,tree) == table : Array<Digits.Number>}) ->
  {Sum.cache(Sum.Domain{area,cap,modulus,tree}) == Band.Cache{area,cap,modulus,table} : Band.Cache}:
  %same : {Sum.cache(Sum.Domain{area,cap,modulus,tree}) == Band.Cache{area,cap,modulus,_} : Band.Cache}
  {==}

def join_view(+area: Nat,+cap: Nat,+modulus: Nat,-table: Array<Digits.Number>,+spectrum: Merge.Spectrum,+fuel: Nat,
  lower: Lower.Cache(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Some{Band.Cache{area,cap,modulus,table}}),
  upper: Laws.Ready(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),spectrum),view: View.Snapshot(Digits.Number,table)) ->
  Laws.Output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Bound.result(Merge.join_count(spectrum,Band.Cache{area,cap,modulus,table},fuel))):
  (+tree,+same) = view
  -copy = View.build(Digits.Number,tree)
  -replayed = Sum.cache(Sum.Domain{area,cap,modulus,tree})
  -actual : Band.Cache = Band.Cache{area,cap,modulus,table}
  transport_output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Merge.join_count(spectrum,replayed,fuel),Merge.join_count(spectrum,actual,fuel),
    Equal.cong(Band.Cache,Merge.Report,cache => Merge.join_count(spectrum,cache,fuel),replayed,actual,
      restored_cache(area,cap,modulus,tree,table,same)),
    Laws.codec_roof_join_count_normal(tree,
      ArrayProof.rewrite_table(~Digits.Number,~Normal.Normal,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),table,copy,
        Equal.sym(Array<Digits.Number>,copy,table,same),cached_coefficients(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),area,cap,modulus,table,lower)),
      area,cap,modulus,spectrum,fuel,upper))

def Laws.codec_roof_join_cache_normal(cache,spectrum,fuel,lower,upper):
  Band.Cache{area,cap,modulus,table} = cache
  join_view(area,cap,modulus,table,spectrum,fuel,lower,upper,View.snapshot(Digits.Number,table))

def Laws.codec_roof_normal_count_weight(quota,limbs,number,bound,count,normal,bound_ok,exact,below):
  (+room,valid) = normal
  +base : Nat = 1n+quota
  +value = Values.value(base,number)
  (exact,Limit.codec_digits_budget_by_value(quota,limbs,room,number,bound,DigitProof.extend_right(base,room,limbs,number,valid),bound_ok,
    A.le_left(count,value,Values.value(base,bound),Equal.sym(Nat,value,count,exact),below)))
