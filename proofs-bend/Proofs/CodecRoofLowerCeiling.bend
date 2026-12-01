import Base
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as A
import ./CodecBinomial.bend as BinomialProof
import ./CodecBinomialLaws.bend as Binomial
import ./CodecFactorOrder.bend as Order
import ./CodecPacked.bend as Packed
import ./CodecRoofAssemblies.bend as AssemblyProof
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofJointBudget.bend as BudgetProof
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLowerAddressLaws.bend as Address
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofLowerCeilingLaws.bend as Laws
import ./CodecRoofPhysicalRow.bend as RowProof
import ./CodecRoofPhysicalRowLaws.bend as Row
import ./CodecWide.bend as Wide

def keep_bounded(pass: Bool,+actual: Nat,+limit: Nat,known: {Nat.is_le(actual,limit) == True{} : Bool}) ->
  {Nat.is_le(Count.keep_weight(pass,actual),limit) == True{} : Bool}:
  match pass:
    case False{}: A.zero_le(limit)
    case True{}: known

def weight(term: Count.Term) -> Nat:
  Count.Term{_,amount} = term
  amount

def physical_weight(+limit: Nat,+cells: +List<Row.Cell>,+picked: Nat,+spare: Nat,
  free: {Row.free_count(cells) == Nat.add(picked,spare) : Nat},valid: Row.consistent(cells)) ->
  {Nat.is_le(weight(Row.physical_term(limit,cells,picked)),Binomial.choices(picked,spare)) == True{} : Bool}:
  +population = Nat.add(Row.forced_count(cells),picked)
  +pass = Bool.and(Nat.is_lt(0n,population),Nat.is_lt(population,limit))
  +count = Row.completions(cells,picked)
  +expected = Binomial.choices(picked,spare)
  %Equal.sym(Nat,count,expected,Row.codec_roof_physical_row_count(cells,picked,spare,free,valid)) :
    {Nat.is_le(Count.keep_weight(pass,_),expected) == True{} : Bool}
  keep_bounded(pass,expected,expected,A.le_refl(expected))

def enumerated(+limit: Nat,+cells: +List<Row.Cell>,spare: Nat,+picked: Nat,+prior: +List<Count.Term>,
  +free: {Row.free_count(cells) == Nat.add(picked,spare) : Nat},+valid: Row.consistent(cells)) ->
  {Nat.is_le(Laws.factor_mass(Row.enumerate(limit,cells,spare,picked,prior)),
    Nat.add(Binomial.suffix_weight(spare,picked),Laws.factor_mass(prior))) == True{} : Bool}:
  match spare:
    case 0n:
      A.add_right(weight(Row.physical_term(limit,cells,picked)),Binomial.choices(picked,0n),Laws.factor_mass(prior),
        physical_weight(limit,cells,picked,0n,free,valid))
    case 1n++k:
      +actual = weight(Row.physical_term(limit,cells,picked))
      +seen = Laws.factor_mass(prior)
      +max_weight = Binomial.choices(picked,1n+k)
      +tail = Binomial.suffix_weight(k,1n+picked)
      +next : +List<Count.Term> = Con{Row.physical_term(limit,cells,picked),prior}
      +actual_total = Laws.factor_mass(Row.enumerate(limit,cells,k,1n+picked,next))
      +future = Nat.add(tail,Nat.add(max_weight,seen))
      A.le_right(actual_total,future,Nat.add(Nat.add(max_weight,tail),seen),
        Equal.trans(Nat,future,Nat.add(max_weight,Nat.add(tail,seen)),Nat.add(Nat.add(max_weight,tail),seen),
          A.add_swap(tail,max_weight,seen),
          Equal.sym(Nat,Nat.add(Nat.add(max_weight,tail),seen),Nat.add(max_weight,Nat.add(tail,seen)),A.add_assoc(max_weight,tail,seen))),
        A.le_trans(actual_total,Nat.add(tail,Nat.add(actual,seen)),future,
          enumerated(limit,cells,k,1n+picked,next,
            Equal.trans(Nat,Row.free_count(cells),Nat.add(picked,1n+k),1n+Nat.add(picked,k),free,A.add_succ(picked,k)),valid),
          A.add_left(tail,Nat.add(actual,seen),Nat.add(max_weight,seen),
            A.add_right(actual,max_weight,seen,physical_weight(limit,cells,picked,1n+k,free,valid)))))

def Laws.codec_roof_physical_factor_mass_bounded(limit,cells,valid):
  +free = Row.free_count(cells)
  +total = Binomial.suffix_weight(free,0n)
  A.le_right(Laws.factor_mass(Row.factor(limit,cells)),Nat.add(total,0n),Nat.pow(2n,free),
    Equal.trans(Nat,Nat.add(total,0n),total,Nat.pow(2n,free),A.add_zero(total),Binomial.codec_binomial_total_exact(free)),
    enumerated(limit,cells,free,0n,[],{==},valid))

def add_bounded(+a: Nat,+b: Nat,+x: Nat,+y: Nat,
  a_ok: {Nat.is_le(a,x) == True{} : Bool},b_ok: {Nat.is_le(b,y) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(a,b),Nat.add(x,y)) == True{} : Bool}:
  A.le_trans(Nat.add(a,b),Nat.add(x,b),Nat.add(x,y),A.add_right(a,x,b,a_ok),A.add_left(x,b,y,b_ok))

def pick_bounded(pass: Bool,+amount: Nat,+limit: Nat,known: {Nat.is_le(amount,limit) == True{} : Bool}) ->
  {Nat.is_le(Bool.pick(Nat,pass,amount,0n),limit) == True{} : Bool}:
  match pass:
    case False{}: A.zero_le(limit)
    case True{}: known

def contributions(+wanted: Nat,+index: Nat,+value: Nat,+limit: Nat,terms: +List<Count.Term>,
  +value_ok: {Nat.is_le(value,limit) == True{} : Bool}) ->
  {Nat.is_le(Address.count(wanted,index,value,terms),Nat.mul(Laws.factor_mass(terms),limit)) == True{} : Bool}:
  match terms:
    case Nil{}: {==}
    case Con{Count.Term{+cells,+factor},+tail}:
      +rest = Laws.factor_mass(tail)
      +a = Nat.mul(factor,limit)
      +b = Nat.mul(rest,limit)
      +total = Address.count(wanted,index,value,terms)
      A.le_right(total,Nat.add(a,b),Nat.mul(Nat.add(factor,rest),limit),
        Equal.sym(Nat,Nat.mul(Nat.add(factor,rest),limit),Nat.add(a,b),Wide.mul_left_sum(factor,rest,limit)),
        add_bounded(Address.term(wanted,index,cells,factor,value),Address.count(wanted,index,value,tail),a,b,
          pick_bounded(Nat.is_eq(Nat.add(index,cells),wanted),Nat.mul(factor,value),a,Wide.mul_fixed(factor,value,limit,value_ok)),
          contributions(wanted,index,value,limit,tail,value_ok)))

def convolved(~before: Polynomial.Polynomial,~limit: Nat,~bound: Laws.Coefficients(~before,~limit),
  +wanted: Nat,left: Nat,+index: Nat,+terms: +List<Count.Term>) ->
  {Nat.is_le(Polynomial.convolve(wanted,left,index,before,terms),Nat.mul(left,Nat.mul(Laws.factor_mass(terms),limit))) == True{} : Bool}:
  match left:
    case 0n: {==}
    case 1n++k:
      +value = Polynomial.coefficient(before,index)
      +each = Nat.mul(Laws.factor_mass(terms),limit)
      add_bounded(Address.count(wanted,index,value,terms),Polynomial.convolve(wanted,k,1n+index,before,terms),
        each,Nat.mul(k,each),contributions(wanted,index,value,limit,terms,bound(index)),
        convolved(~before,~limit,~bound,wanted,k,1n+index,terms))

def tabulated(~before: Polynomial.Polynomial,~limit: Nat,~bound: Laws.Coefficients(~before,~limit),
  +slots: Nat,left: Nat,+index: Nat,+terms: +List<Count.Term>,wanted: Nat) ->
  {Nat.is_le(Polynomial.at(wanted,Polynomial.row_coefficients(slots,left,index,before,terms)),
    Nat.mul(slots,Nat.mul(Laws.factor_mass(terms),limit))) == True{} : Bool}:
  match left wanted:
    case 0n 0n: A.zero_le(Nat.mul(slots,Nat.mul(Laws.factor_mass(terms),limit)))
    case 0n 1n+n: A.zero_le(Nat.mul(slots,Nat.mul(Laws.factor_mass(terms),limit)))
    case 1n++k 0n: convolved(~before,~limit,~bound,index,slots,0n,terms)
    case 1n++k 1n+n: tabulated(~before,~limit,~bound,slots,k,1n+index,terms,n)

def appended(~before: Polynomial.Polynomial,~limit: Nat,~bound: Laws.Coefficients(~before,~limit),
  +slots: Nat,+terms: +List<Count.Term>,+row_limit: Nat,
  row_ok: {Nat.is_le(Laws.factor_mass(terms),row_limit) == True{} : Bool},+wanted: Nat) ->
  {Nat.is_le(Polynomial.coefficient(Polynomial.append_row(slots,before,terms),wanted),
    Nat.mul(Nat.mul(slots,row_limit),limit)) == True{} : Bool}:
  +actual = Polynomial.coefficient(Polynomial.append_row(slots,before,terms),wanted)
  +sum = Laws.factor_mass(terms)
  +cap = Nat.mul(Nat.mul(slots,row_limit),limit)
  A.le_trans(actual,Nat.mul(slots,Nat.mul(sum,limit)),cap,
    tabulated(~before,~limit,~bound,slots,slots,0n,terms,wanted),
    A.le_right(Nat.mul(slots,Nat.mul(sum,limit)),Nat.mul(slots,Nat.mul(row_limit,limit)),cap,
      Equal.sym(Nat,cap,Nat.mul(slots,Nat.mul(row_limit,limit)),Wide.mul_assoc(slots,row_limit,limit)),
      Wide.mul_fixed(slots,Nat.mul(sum,limit),Nat.mul(row_limit,limit),Packed.mul_right(sum,row_limit,limit,row_ok))))

def free_fits(cells: +List<Row.Cell>) -> {Nat.is_le(Row.free_count(cells),Row.width(cells)) == True{} : Bool}:
  match cells:
    case Nil{}: {==}
    case Con{Row.Free{},tail}: free_fits(tail)
    case Con{Row.Vacant{},+tail}: A.le_step(Row.free_count(tail),Row.width(tail),free_fits(tail))
    case Con{Row.Filled{},+tail}: A.le_step(Row.free_count(tail),Row.width(tail),free_fits(tail))
    case Con{Row.Conflict{},+tail}: A.le_step(Row.free_count(tail),Row.width(tail),free_fits(tail))

def mask_width(+row: Nat,+fixed: +List<Count.Fixed>) ->
  {Row.width(Row.constraints(row,fixed)) == List.length(&2,Count.Fixed,fixed) : Nat}:
  match fixed:
    case Nil{}: {==}
    case Con{Count.Fixed{_,_},+rest}:
      Equal.cong(Nat,Nat,n => 1n+n,Row.width(Row.constraints(row,rest)),List.length(&2,Count.Fixed,rest),mask_width(row,rest))

def factor_bounded(+row: Nat,+fixed: +List<Count.Fixed>,+limit: Nat,valid: Row.consistent(Row.constraints(row,fixed))) ->
  {Nat.is_le(Laws.factor_mass(Row.factor(limit,Row.constraints(row,fixed))),Nat.pow(2n,List.length(&2,Count.Fixed,fixed))) == True{} : Bool}:
  +masks = Row.constraints(row,fixed)
  +free = Row.free_count(masks)
  +width = List.length(&2,Count.Fixed,fixed)
  A.le_trans(Laws.factor_mass(Row.factor(limit,masks)),Nat.pow(2n,free),Nat.pow(2n,width),
    Laws.codec_roof_physical_factor_mass_bounded(limit,masks,valid),
    Wide.pow_exponent(free,width,2n,A.le_right(free,Row.width(masks),width,mask_width(row,fixed),free_fits(masks)),{==}))

def grow(+x: Nat,+y: Nat,+seed: Nat) ->
  {Nat.mul(x,Nat.mul(y,seed)) == Nat.mul(Nat.mul(y,x),seed) : Nat}:
  Equal.trans(Nat,Nat.mul(x,Nat.mul(y,seed)),Nat.mul(Nat.mul(x,y),seed),Nat.mul(Nat.mul(y,x),seed),
    Equal.sym(Nat,Nat.mul(Nat.mul(x,y),seed),Nat.mul(x,Nat.mul(y,seed)),Wide.mul_assoc(x,y,seed)),
    Equal.cong(Nat,Nat,k => Nat.mul(k,seed),Nat.mul(x,y),Nat.mul(y,x),Order.mul_comm(x,y)))

def accumulated(~limit: Nat,~slots: Nat,~fixed: +List<Count.Fixed>,~model: Polynomial.Polynomial,~initial: Nat,
  ~bound: Laws.Coefficients(~model,~initial),+rows: Nat,valid: Row.ValidRows(rows,fixed),+wanted: Nat) ->
  {Nat.is_le(Polynomial.coefficient(Row.product(rows,limit,slots,fixed,model),wanted),
    Nat.mul(Laws.ceiling(rows,slots,List.length(&2,Count.Fixed,fixed)),initial)) == True{} : Bool}:
  match rows:
    case 0n:
      A.le_right(Polynomial.coefficient(model,wanted),initial,Nat.mul(1n,initial),
        Equal.sym(Nat,Nat.mul(1n,initial),initial,A.add_zero(initial)),bound(wanted))
    case 1n++k:
      (+row_ok,tail_ok) = valid
      +terms = Row.factor(limit,Row.constraints(k,fixed))
      +next = Polynomial.append_row(slots,model,terms)
      +width = List.length(&2,Count.Fixed,fixed)
      +maximum = Nat.pow(2n,width)
      +step = Nat.mul(slots,maximum)
      +power = Laws.ceiling(k,slots,width)
      +advanced = Nat.mul(step,initial)
      A.le_right(Polynomial.coefficient(Row.product(k,limit,slots,fixed,next),wanted),
        Nat.mul(power,advanced),Nat.mul(Laws.ceiling(1n+k,slots,width),initial),grow(power,step,initial),
        accumulated(~limit,~slots,~fixed,~next,~advanced,
          ~(index => appended(~model,~initial,~bound,slots,terms,maximum,factor_bounded(k,fixed,limit,row_ok),index)),k,tail_ok,wanted))

def seed(+index: Nat) -> {Nat.is_le(Polynomial.coefficient(Polynomial.EmptyBand{},index),1n) == True{} : Bool}:
  match index:
    case 0n: {==}
    case 1n+k: {==}

def Laws.codec_roof_assembled_coefficients_bounded(rows,limit,slots,fixed,valid):
  index =>
    +assembly = Assembly.sizes(Assembly.assemble(rows,limit,slots,fixed,Assembly.Seed{}))
    +physical = Row.product(rows,limit,slots,fixed,Polynomial.EmptyBand{})
    +maximum = Laws.ceiling(rows,slots,List.length(&2,Count.Fixed,fixed))
    %Equal.sym(Polynomial.Polynomial,assembly,physical,AssemblyProof.assembled_length(rows,limit,slots,fixed,Assembly.Seed{})) :
      {Nat.is_le(Polynomial.coefficient(_,index),maximum) == True{} : Bool}
    A.le_right(Polynomial.coefficient(physical,index),Nat.mul(maximum,1n),maximum,Order.mul_one(maximum),
      accumulated(~limit,~slots,~fixed,~Polynomial.EmptyBand{},~1n,~seed,rows,valid,index))

def selected(~model: Polynomial.Polynomial,~limit: Nat,~bound: Laws.Coefficients(~model,~limit),
  +area: Nat,+index: Nat,+holes: Nat,+cells: Nat,+cap: Nat,+modulus: Nat) ->
  {Nat.is_le(Budget.selected(model,area,index,holes,cells,cap,modulus),limit) == True{} : Bool}:
  pick_bounded(Budget.accepts(area,holes,index,cells,cap,modulus),Polynomial.coefficient(model,index),limit,bound(index))

def summed(~model: Polynomial.Polynomial,~limit: Nat,~bound: Laws.Coefficients(~model,~limit),
  +area: Nat,left: Nat,+index: Nat,+holes: Nat,+cells: Nat,+cap: Nat,+modulus: Nat) ->
  {Nat.is_le(Budget.every(model,area,left,index,holes,cells,cap,modulus),Nat.mul(1n+left,limit)) == True{} : Bool}:
  match left:
    case 0n:
      A.le_right(Budget.selected(model,area,index,holes,cells,cap,modulus),limit,Nat.mul(1n,limit),
        Equal.sym(Nat,Nat.mul(1n,limit),limit,A.add_zero(limit)),selected(~model,~limit,~bound,area,index,holes,cells,cap,modulus))
    case 1n++k:
      add_bounded(Budget.selected(model,area,index,holes,cells,cap,modulus),Budget.every(model,area,k,1n+index,holes,cells,cap,modulus),
        limit,Nat.mul(1n+k,limit),selected(~model,~limit,~bound,area,index,holes,cells,cap,modulus),
        summed(~model,~limit,~bound,area,k,1n+index,holes,cells,cap,modulus))

def Laws.codec_roof_assembly_weight_bounded(rows,width,area,fixed,valid,holes,cells,cap,modulus):
  +slots : Nat = 1n+area
  +model = Assembly.sizes(Assembly.assemble(rows,width,slots,fixed,Assembly.Seed{}))
  +maximum = Laws.ceiling(rows,slots,List.length(&2,Count.Fixed,fixed))
  summed(~model,~maximum,~Laws.codec_roof_assembled_coefficients_bounded(~rows,~width,~slots,~fixed,valid),
    area,area,0n,holes,cells,cap,modulus)
