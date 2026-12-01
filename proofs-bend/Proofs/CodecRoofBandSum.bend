import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as A
import ./CodecArrayUpdate.bend as View
import ./CodecArrayUpdateLaws.bend as ArrayModel
import ./CodecRoofBandSumLaws.bend as Laws

def actual_read(+tree: View.Tree<Digits.Number>,+index: Nat,
  checked: View.ReadAt(Digits.Number,View.build(Digits.Number,tree),ArrayModel.extent(Digits.Number,View.build(Digits.Number,tree)),U32.from_nat(index))) ->
  {Array.get(Digits.Number,View.build(Digits.Number,tree),U32.from_nat(index)) ==
    (View.build(Digits.Number,tree),Laws.coefficient(tree,index)) : Array<Digits.Number> & Digits.Number}:
  (+value,(native,model)) = checked
  -table = View.build(Digits.Number,tree)
  +wanted = Laws.coefficient(tree,index)
  Equal.trans(Array<Digits.Number> & Digits.Number,Array.get(Digits.Number,table,U32.from_nat(index)),
    (table,value),(table,wanted),native,
    Equal.cong(Digits.Number,Array<Digits.Number> & Digits.Number,n => (table,n),value,wanted,Equal.sym(Digits.Number,wanted,value,model)))

def read_exact(+tree: View.Tree<Digits.Number>,+index: Nat) ->
  {Array.get(Digits.Number,View.build(Digits.Number,tree),U32.from_nat(index)) ==
    (View.build(Digits.Number,tree),Laws.coefficient(tree,index)) : Array<Digits.Number> & Digits.Number}:
  actual_read(tree,index,View.native_read_at_known_size(Digits.Number,View.build(Digits.Number,tree),ArrayModel.extent(Digits.Number,View.build(Digits.Number,tree)),
    U32.from_nat(index),View.size_matches(Digits.Number,View.build(Digits.Number,tree))))

def adapt(~T: Type,~mass: Digits.Number -> Nat,-original: T,-actual: T & Digits.Number,-after: T & Digits.Number,
  -expected: Nat,-target: Nat,
  same_run: {actual == after : T & Digits.Number},same_count: {expected == target : Nat},
  known: Laws.Counted(~T,~mass,original,after,expected)) ->
  Laws.Counted(~T,~mass,original,actual,target):
  (+value,(run,count)) = known
  (value,(Equal.trans(T & Digits.Number,actual,after,(original,value),same_run,run),
    Equal.trans(Nat,mass(value),expected,target,count,same_count)))

def add_first(+prior: Nat,+first: Nat,+more: Nat,+stepped: Nat,
  equal: {stepped == Nat.add(prior,first) : Nat}) ->
  {Nat.add(stepped,more) == Nat.add(prior,Nat.add(first,more)) : Nat}:
  Equal.trans(Nat,Nat.add(stepped,more),Nat.add(Nat.add(prior,first),more),Nat.add(prior,Nat.add(first,more)),
    Equal.cong(Nat,Nat,n => Nat.add(n,more),stepped,Nat.add(prior,first),equal),A.add_assoc(prior,first,more))

def through_read(~mass: Digits.Number -> Nat,
  +tree: View.Tree<Digits.Number>,+left: Nat,+index: Nat,+need: Nat,+cells: Nat,+modulus: Nat,+prior: Digits.Number,-expected: Nat,
  checked: Laws.Counted(~Array<Digits.Number>,~mass,View.build(Digits.Number,tree),
    Count.total(left,index,need,cells,modulus,(View.build(Digits.Number,tree),Laws.coefficient(tree,index)),prior),expected)) ->
  Laws.Counted(~Array<Digits.Number>,~mass,View.build(Digits.Number,tree),
    Count.total(left,index,need,cells,modulus,Array.get(Digits.Number,View.build(Digits.Number,tree),U32.from_nat(index)),prior),expected):
  -table = View.build(Digits.Number,tree)
  -entry = Array.get(Digits.Number,table,U32.from_nat(index))
  -observed : Array<Digits.Number> & Digits.Number = (table,Laws.coefficient(tree,index))
  +from_entry = Equal.cong(Array<Digits.Number> & Digits.Number,Array<Digits.Number> & Digits.Number,
    known => Count.total(left,index,need,cells,modulus,known,prior),entry,observed,read_exact(tree,index))
  adapt(~Array<Digits.Number>,~mass,table,Count.total(left,index,need,cells,modulus,entry,prior),
    Count.total(left,index,need,cells,modulus,observed,prior),expected,expected,from_entry,{==},checked)

def cells_total(~mass: Digits.Number -> Nat,
  ~deposit: @+pass: Bool -> @+a: Digits.Number -> @+b: Digits.Number ->
    {mass(Count.finish_one(pass,b,a)) == Nat.add(mass(a),Bool.pick(Nat,pass,mass(b),0n)) : Nat},
  +tree: View.Tree<Digits.Number>,left: Nat,+index: Nat,+need: Nat,+cells: Nat,+modulus: Nat,+prior: Digits.Number) ->
  Laws.Counted(~Array<Digits.Number>,~mass,View.build(Digits.Number,tree),
    Count.total(left,index,need,cells,modulus,Array.get(Digits.Number,View.build(Digits.Number,tree),U32.from_nat(index)),prior),
    Nat.add(mass(prior),Laws.segment(~mass,tree,left,index,need,cells,modulus))):
  match left:
    case 0n:
      +amount = Laws.coefficient(tree,index)
      +pass = Count.accept_segment(index,need,cells,modulus)
      +step = Count.finish_one(pass,amount,prior)
      through_read(~mass,tree,0n,index,need,cells,modulus,prior,Nat.add(mass(prior),Laws.cell(~mass,tree,index,need,cells,modulus)),
        (step,({==},deposit(pass,prior,amount))))
    case 1n++k:
      -table = View.build(Digits.Number,tree)
      +amount = Laws.coefficient(tree,index)
      +pass = Count.accept_segment(index,need,cells,modulus)
      +step = Count.finish_one(pass,amount,prior)
      +next : Nat = 1n+index
      +first = Laws.cell(~mass,tree,index,need,cells,modulus)
      +more = Laws.segment(~mass,tree,k,next,need,cells,modulus)
      +expected = Nat.add(mass(prior),Nat.add(first,more))
      -after = Count.total(k,next,need,cells,modulus,Array.get(Digits.Number,table,U32.from_nat(next)),step)
      through_read(~mass,tree,left,index,need,cells,modulus,prior,expected,
        adapt(~Array<Digits.Number>,~mass,table,after,after,Nat.add(mass(step),more),expected,{==},
          add_first(mass(prior),first,more,mass(step),deposit(pass,prior,amount)),
          cells_total(~mass,~deposit,tree,k,next,need,cells,modulus,step)))

def cache_result(~mass: Digits.Number -> Nat,+area: Nat,+cap: Nat,+modulus: Nat,+tree: View.Tree<Digits.Number>,
  -got: Array<Digits.Number> & Digits.Number,-expected: Nat,
  counted: Laws.Counted(~Array<Digits.Number>,~mass,View.build(Digits.Number,tree),got,expected)) ->
  Laws.Counted(~Band.Cache,~mass,Laws.cache(Laws.Domain{area,cap,modulus,tree}),Band.keep_cache(area,cap,modulus,got),expected):
  (+amount,(same,exact)) = counted
  (amount,(Equal.cong(Array<Digits.Number> & Digits.Number,Band.Cache & Digits.Number,Band.keep_cache(area,cap,modulus),got,
    (View.build(Digits.Number,tree),amount),same),exact))

def checked_weight(~mass: Digits.Number -> Nat,
  ~deposit: @+pass: Bool -> @+a: Digits.Number -> @+b: Digits.Number ->
    {mass(Count.finish_one(pass,b,a)) == Nat.add(mass(a),Bool.pick(Nat,pass,mass(b),0n)) : Nat},
  pass: Bool,+area: Nat,+cap: Nat,+modulus: Nat,+tree: View.Tree<Digits.Number>,+holes: Nat,+cells: Nat,
  +zero: {mass(Digits.NumberZero{}) == 0n : Nat}) ->
  Laws.Counted(~Band.Cache,~mass,Laws.cache(Laws.Domain{area,cap,modulus,tree}),
    Band.weight_if(pass,area,cap,modulus,holes,cells,View.build(Digits.Number,tree)),
    Bool.pick(Nat,pass,Laws.segment(~mass,tree,Nat.sub(area,Band.required_lower(area,cap,holes)),
      Band.required_lower(area,cap,holes),Band.required_lower(area,cap,holes),cells,modulus),0n)):
  match pass:
    case False{}: (Digits.NumberZero{},({==},zero))
    case True{}:
      +need = Band.required_lower(area,cap,holes)
      +left = Nat.sub(area,need)
      +count = Laws.segment(~mass,tree,left,need,need,cells,modulus)
      -got = Count.total(left,need,need,cells,modulus,Array.get(Digits.Number,View.build(Digits.Number,tree),U32.from_nat(need)),Digits.NumberZero{})
      cache_result(~mass,area,cap,modulus,tree,got,count,
        adapt(~Array<Digits.Number>,~mass,View.build(Digits.Number,tree),got,got,Nat.add(mass(Digits.NumberZero{}),count),count,
          {==},Equal.cong(Nat,Nat,n => Nat.add(n,count),mass(Digits.NumberZero{}),0n,zero),
          cells_total(~mass,~deposit,tree,left,need,need,cells,modulus,Digits.NumberZero{})))

def Laws.codec_roof_band_weight_exact(mass,deposit,domain,holes,cells,zero):
  Laws.Domain{area,cap,modulus,tree} = domain
  checked_weight(~mass,~deposit,Nat.is_le(holes,cap),area,cap,modulus,tree,holes,cells,zero)

def term_sum(~accumulate: Digits.Number -> Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~combine: @+prior: Digits.Number -> @+upper: Digits.Number -> @+lower: Digits.Number ->
    {mass(accumulate(prior,upper,lower)) == Nat.add(mass(prior),Nat.mul(mass(upper),mass(lower))) : Nat},
  +domain: Laws.Domain,+holes: Nat,+cells: Nat,+ways: Digits.Number,+rest: +List<Band.Upper>,+prior: Digits.Number,
  weighed: Laws.Counted(~Band.Cache,~mass,Laws.cache(domain),Band.weight(Laws.cache(domain),holes,cells),Laws.lower(~mass,domain,holes,cells)),
  resume: @+next: Digits.Number -> Laws.Counted(~Band.Cache,~mass,Laws.cache(domain),Band.sum_with(~accumulate,rest,Laws.cache(domain),next),
    Nat.add(mass(next),Laws.total(~mass,domain,rest)))) ->
  Laws.Counted(~Band.Cache,~mass,Laws.cache(domain),Band.sum_with(~accumulate,Con{Band.Upper{holes,cells,ways},rest},Laws.cache(domain),prior),
    Nat.add(mass(prior),Laws.total(~mass,domain,Con{Band.Upper{holes,cells,ways},rest}))):
  (+weight,(same,exact)) = weighed
  -cache = Laws.cache(domain)
  +stepped = accumulate(prior,ways,weight)
  +first = Nat.mul(mass(ways),Laws.lower(~mass,domain,holes,cells))
  +more = Laws.total(~mass,domain,rest)
  +sum_weight = Equal.trans(Nat,mass(stepped),Nat.add(mass(prior),Nat.mul(mass(ways),mass(weight))),
    Nat.add(mass(prior),first),combine(prior,ways,weight),
    Equal.cong(Nat,Nat,n => Nat.add(mass(prior),Nat.mul(mass(ways),n)),mass(weight),Laws.lower(~mass,domain,holes,cells),exact))
  +follow = Equal.cong(Band.Cache & Digits.Number,Band.Cache & Digits.Number,input =>
    Band.combine_term(~accumulate,input,ways,prior,next => count => Band.sum_with(~accumulate,rest,next,count)),
    Band.weight(cache,holes,cells),(cache,weight),same)
  adapt(~Band.Cache,~mass,cache,Band.sum_with(~accumulate,Con{Band.Upper{holes,cells,ways},rest},cache,prior),Band.sum_with(~accumulate,rest,cache,stepped),
    Nat.add(mass(stepped),more),Nat.add(mass(prior),Nat.add(first,more)),
    follow,add_first(mass(prior),first,more,mass(stepped),sum_weight),resume(stepped))

def Laws.codec_roof_band_sum_with_exact(accumulate,mass,deposit,combine,domain,upper,initial,zero):
  match upper:
    case Nil{}: (initial,({==},Equal.sym(Nat,Nat.add(mass(initial),0n),mass(initial),A.add_zero(mass(initial)))))
    case Con{Band.Upper{+holes,+cells,+ways},+rest}:
      term_sum(~accumulate,~mass,~combine,domain,holes,cells,ways,rest,initial,
        Laws.codec_roof_band_weight_exact(~mass,~deposit,domain,holes,cells,zero),
        next => Laws.codec_roof_band_sum_with_exact(~accumulate,~mass,~deposit,~combine,domain,rest,next,zero))

def Laws.codec_roof_band_sum_exact(mass,deposit,combine,domain,upper,initial,zero):
  Laws.codec_roof_band_sum_with_exact(~Band.accumulate,~mass,~deposit,~combine,domain,upper,initial,zero)
