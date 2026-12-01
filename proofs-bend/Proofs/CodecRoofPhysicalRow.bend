import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as A
import ./CodecBinomial.bend as BinomialProof
import ./CodecBinomialLaws.bend as Binomial
import ../Tetris/CodecFactors.bend as Factors
import ./CodecRoofLowerPolynomial.bend as PolynomialProof
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofPopulationLaws.bend as Population
import ./CodecQuery.bend as Query
import ./CodecRoofPhysicalRowLaws.bend as Laws

def extend_shape(required: Bool,forbidden: Bool,+masks: +List<Laws.Cell>) ->
  {Laws.shape(Con{Laws.mask(required,forbidden),masks}) == Count.append_row(required,forbidden,Laws.shape(masks)) : Count.Row}:
  match required forbidden:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def Laws.codec_roof_physical_row_shape(row,columns):
  match columns:
    case Nil{}: {==}
    case Con{Count.Fixed{ones,zeros},+rest}:
      +bit = U32.shln(1,row)
      +a = U32.is_ne(U32.and(ones,bit),0)
      +b = U32.is_ne(U32.and(zeros,bit),0)
      +masks = Laws.constraints(row,rest)
      Equal.trans(Count.Row,Laws.shape(Con{Laws.mask(a,b),masks}),Count.append_row(a,b,Laws.shape(masks)),
        Count.append_row(a,b,Count.row_at(rest,row)),extend_shape(a,b,masks),
        Equal.cong(Count.Row,Count.Row,s => Count.append_row(a,b,s),Laws.shape(masks),Count.row_at(rest,row),
          Laws.codec_roof_physical_row_shape(row,rest)))

def denied(+n: Nat,+word: Word(n)) -> {Board.accepted(n,Laws.deny(n),word) == False{} : Bool}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{},tail}: denied(k,tail)
    case 1n+k WCon{True{},tail}: denied(k,tail)

def Laws.codec_roof_physical_row_language(cells,picked,word):
  match cells picked word:
    case Nil{} 0n WNil{}: {==}
    case Nil{} 1n+k WNil{}: {==}
    case Con{Laws.Vacant{},rest} k WCon{False{},tail}: Laws.codec_roof_physical_row_language(rest,k,tail)
    case Con{Laws.Vacant{},rest} k WCon{True{},tail}: denied(Laws.width(rest),tail)
    case Con{Laws.Filled{},rest} k WCon{True{},tail}: Laws.codec_roof_physical_row_language(rest,k,tail)
    case Con{Laws.Filled{},rest} k WCon{False{},tail}: denied(Laws.width(rest),tail)
    case Con{Laws.Conflict{},rest} k WCon{head,tail}: denied(1n+Laws.width(rest),WCon{head,tail})
    case Con{Laws.Free{},rest} 0n WCon{False{},tail}: Laws.codec_roof_physical_row_language(rest,0n,tail)
    case Con{Laws.Free{},rest} 0n WCon{True{},tail}: denied(Laws.width(rest),tail)
    case Con{Laws.Free{},rest} 1n+k WCon{False{},tail}: Laws.codec_roof_physical_row_language(rest,1n+k,tail)
    case Con{Laws.Free{},rest} 1n+k WCon{True{},tail}: Laws.codec_roof_physical_row_language(rest,k,tail)

def deny_count(+n: Nat) -> {Board.count(n,Laws.deny(n)) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n++k:
      +mass = Board.count(k,Laws.deny(k))
      +empty = deny_count(k)
      Query.sum_exact(mass,mass,0n,0n,empty,empty)

def count_matches(+cells: +List<Laws.Cell>,+picked: Nat,+valid: Laws.consistent(cells)) ->
  {Laws.completions(cells,picked) == BinomialProof.choice_mass(Laws.free_count(cells),picked) : Nat}:
  match cells picked:
    case Nil{} 0n: {==}
    case Nil{} 1n+k: {==}
    case Con{Laws.Conflict{},+rest} k: Empty.absurd({Laws.completions(Con{Laws.Conflict{},rest},k) == BinomialProof.choice_mass(Laws.free_count(Con{Laws.Conflict{},rest}),k) : Nat},valid)
    case Con{Laws.Filled{},+rest} +k:
      +n = Laws.width(rest)
      +base = Laws.completions(rest,k)
      +empty = Board.count(n,Laws.deny(n))
      Query.sum_exact(empty,base,0n,BinomialProof.choice_mass(Laws.free_count(rest),k),deny_count(n),count_matches(rest,k,valid))
    case Con{Laws.Vacant{},+rest} +k:
      +n = Laws.width(rest)
      +base = Laws.completions(rest,k)
      +empty = Board.count(n,Laws.deny(n))
      +expected = BinomialProof.choice_mass(Laws.free_count(rest),k)
      Equal.trans(Nat,Nat.add(base,empty),Nat.add(empty,base),expected,A.add_comm(base,empty),
        Query.sum_exact(empty,base,0n,expected,deny_count(n),count_matches(rest,k,valid)))
    case Con{Laws.Free{},+rest} 0n:
      +n = Laws.width(rest)
      +f = Laws.free_count(rest)
      +base = Laws.completions(rest,0n)
      +empty = Board.count(n,Laws.deny(n))
      +expected = BinomialProof.choice_mass(f,0n)
      Equal.trans(Nat,Nat.add(base,empty),expected,BinomialProof.choice_mass(1n+f,0n),
        Equal.trans(Nat,Nat.add(base,empty),Nat.add(empty,base),expected,A.add_comm(base,empty),
          Query.sum_exact(empty,base,0n,expected,deny_count(n),count_matches(rest,0n,valid))),
        Equal.trans(Nat,expected,1n,BinomialProof.choice_mass(1n+f,0n),
          BinomialProof.full_count(f),Equal.sym(Nat,BinomialProof.choice_mass(1n+f,0n),1n,BinomialProof.full_count(1n+f))))
    case Con{Laws.Free{},+rest} 1n++k:
      +f = Laws.free_count(rest)
      +one = Laws.completions(rest,k)
      +zero = Laws.completions(rest,1n+k)
      +a = BinomialProof.choice_mass(f,k)
      +b = BinomialProof.choice_mass(f,1n+k)
      Equal.trans(Nat,Nat.add(zero,one),Nat.add(one,zero),Nat.add(a,b),A.add_comm(zero,one),
        Query.sum_exact(one,zero,a,b,count_matches(rest,k,valid),count_matches(rest,1n+k,valid)))

def Laws.codec_roof_physical_row_count(cells,picked,spare,free,valid):
  Equal.trans(Nat,Laws.completions(cells,picked),BinomialProof.choice_mass(Laws.free_count(cells),picked),Binomial.choices(picked,spare),
    count_matches(cells,picked,valid),
    Equal.trans(Nat,BinomialProof.choice_mass(Laws.free_count(cells),picked),BinomialProof.choice_mass(Nat.add(picked,spare),picked),Binomial.choices(picked,spare),
      Equal.cong(Nat,Nat,n => BinomialProof.choice_mass(n,picked),Laws.free_count(cells),Nat.add(picked,spare),free),
      Binomial.codec_binomial_choice_count(picked,spare)))

def Laws.codec_roof_physical_row_occupancy(cells,picked,word,accepted):
  match cells picked word:
    case Nil{} 0n WNil{}: {==}
    case Nil{} 1n+k WNil{}: Empty.absurd({0n == 1n+k : Nat},A.false_true(accepted))
    case Con{Laws.Vacant{},rest} k WCon{False{},tail}: Laws.codec_roof_physical_row_occupancy(rest,k,tail,accepted)
    case Con{Laws.Filled{},+rest} +k WCon{True{},+tail}:
      +a = Cells.count(Laws.width(rest),tail)
      +b = Nat.add(Laws.forced_count(rest),k)
      Equal.cong(Nat,Nat,n => 1n+n,a,b,Laws.codec_roof_physical_row_occupancy(rest,k,tail,accepted))
    case Con{Laws.Free{},rest} k WCon{False{},tail}: Laws.codec_roof_physical_row_occupancy(rest,k,tail,accepted)
    case Con{Laws.Free{},+rest} 1n++k WCon{True{},+tail}:
      +a = Cells.count(Laws.width(rest),tail)
      +f = Laws.forced_count(rest)
      +b = Nat.add(f,k)
      Equal.trans(Nat,1n+a,1n+b,Nat.add(f,1n+k),
        Equal.cong(Nat,Nat,n => 1n+n,a,b,Laws.codec_roof_physical_row_occupancy(rest,k,tail,accepted)),
        Equal.sym(Nat,Nat.add(f,1n+k),1n+b,A.add_succ(f,k)))
    case Con{Laws.Free{},+rest} 0n WCon{True{},tail}:
      Empty.absurd({1n+Cells.count(Laws.width(rest),tail) == Nat.add(Laws.forced_count(rest),0n) : Nat},A.false_true(accepted))
    case Con{Laws.Vacant{},+rest} k WCon{True{},tail}:
      Empty.absurd({1n+Cells.count(Laws.width(rest),tail) == Nat.add(Laws.forced_count(rest),k) : Nat},A.false_true(accepted))
    case Con{Laws.Filled{},+rest} k WCon{False{},tail}:
      Empty.absurd({Cells.count(Laws.width(rest),tail) == 1n+Nat.add(Laws.forced_count(rest),k) : Nat},A.false_true(accepted))
    case Con{Laws.Conflict{},+rest} k WCon{bit,tail}:
      Empty.absurd({Cells.count(1n+Laws.width(rest),WCon{bit,tail}) == 1n+Nat.add(Laws.forced_count(rest),k) : Nat},A.false_true(accepted))

def term_exact(+limit: Nat,+cells: +List<Laws.Cell>,+picked: Nat,+spare: Nat,
  free: {Laws.free_count(cells) == Nat.add(picked,spare) : Nat},valid: Laws.consistent(cells)) ->
  {Count.Term{Nat.add(Laws.forced_count(cells),picked),Count.keep_weight(Count.allowed(limit,Laws.forced_count(cells),picked),Binomial.choices(picked,spare))} ==
    Laws.physical_term(limit,cells,picked) : Count.Term}:
  +forced = Laws.forced_count(cells)
  Equal.cong(Nat,Count.Term,n => Count.Term{Nat.add(forced,picked),Count.keep_weight(Count.allowed(limit,forced,picked),n)},
    Binomial.choices(picked,spare),Laws.completions(cells,picked),
    Equal.sym(Nat,Laws.completions(cells,picked),Binomial.choices(picked,spare),Laws.codec_roof_physical_row_count(cells,picked,spare,free,valid)))

def terms_exact(+limit: Nat,+cells: +List<Laws.Cell>,spare: Nat,+picked: Nat,+prior: +List<Factors.Term>,
  +free: {Laws.free_count(cells) == Nat.add(picked,spare) : Nat},+valid: Laws.consistent(cells)) ->
  {Count.row_terms(limit,Laws.forced_count(cells),Binomial.weighted_fillings(spare,picked,spare,0n,1n,picked,prior)) ==
    Laws.enumerate(limit,cells,spare,picked,Count.row_terms(limit,Laws.forced_count(cells),prior)) : +List<Count.Term>}:
  match spare:
    case 0n:
      +forced = Laws.forced_count(cells)
      Equal.cong(Count.Term,+List<Count.Term>,t => Con{t,Count.row_terms(limit,forced,prior)},
        Count.Term{Nat.add(forced,picked),Count.keep_weight(Count.allowed(limit,forced,picked),Binomial.choices(picked,0n))},
        Laws.physical_term(limit,cells,picked),term_exact(limit,cells,picked,0n,free,valid))
    case 1n++k:
      +forced = Laws.forced_count(cells)
      +weight = Binomial.choices(picked,1n+k)
      +native : Count.Term = Count.Term{Nat.add(forced,picked),Count.keep_weight(Count.allowed(limit,forced,picked),weight)}
      +physical = Laws.physical_term(limit,cells,picked)
      +tail = Count.row_terms(limit,forced,prior)
      +next : +List<Factors.Term> = Con{Factors.Monomial{picked,Nat.mod(Nat.sub(0n,picked),1n),weight},prior}
      +same = Equal.trans(Nat,Laws.free_count(cells),Nat.add(picked,1n+k),Nat.add(1n+picked,k),free,A.add_succ(picked,k))
      Equal.trans(+List<Count.Term>,
        Count.row_terms(limit,forced,Binomial.weighted_fillings(k,1n+picked,k,0n,1n,1n+picked,next)),
        Laws.enumerate(limit,cells,k,1n+picked,Con{native,tail}),
        Laws.enumerate(limit,cells,k,1n+picked,Con{physical,tail}),
        terms_exact(limit,cells,k,1n+picked,next,same,valid),
        Equal.cong(Count.Term,+List<Count.Term>,t => Laws.enumerate(limit,cells,k,1n+picked,Con{t,tail}),
          native,physical,term_exact(limit,cells,picked,1n+k,free,valid)))

def Laws.codec_roof_physical_row_factor(limit,cells,valid):
  +free = Laws.free_count(cells)
  terms_exact(limit,cells,free,0n,[],{==},valid)

def row_factor_exact(+row: Nat,+limit: Nat,+fixed: +List<Count.Fixed>,valid: Laws.consistent(Laws.constraints(row,fixed))) ->
  {Population.population_factor(limit,Count.row_at(fixed,row)) == Laws.factor(limit,Laws.constraints(row,fixed)) : +List<Count.Term>}:
  +masks = Laws.constraints(row,fixed)
  +native = Count.row_at(fixed,row)
  +physical = Laws.shape(masks)
  Equal.trans(+List<Count.Term>,Population.population_factor(limit,native),Population.population_factor(limit,physical),Laws.factor(limit,masks),
    Equal.cong(Count.Row,+List<Count.Term>,s => Population.population_factor(limit,s),native,physical,
      Equal.sym(Count.Row,physical,native,Laws.codec_roof_physical_row_shape(row,fixed))),
    Laws.codec_roof_physical_row_factor(limit,masks,valid))

def append_exact(+rows: Nat,+limit: Nat,+slots: Nat,+fixed: +List<Count.Fixed>,+before: Polynomial.Polynomial,
  +native: +List<Count.Term>,+physical: +List<Count.Term>,same: {native == physical : +List<Count.Term>},
  next: {Polynomial.product(~Population.population_factor,rows,limit,slots,fixed,Polynomial.append_row(slots,before,physical)) ==
    Laws.product(rows,limit,slots,fixed,Polynomial.append_row(slots,before,physical)) : Polynomial.Polynomial}) ->
  {Polynomial.product(~Population.population_factor,rows,limit,slots,fixed,Polynomial.append_row(slots,before,native)) ==
    Laws.product(rows,limit,slots,fixed,Polynomial.append_row(slots,before,physical)) : Polynomial.Polynomial}:
  +a = Polynomial.append_row(slots,before,native)
  +b = Polynomial.append_row(slots,before,physical)
  Equal.trans(Polynomial.Polynomial,Polynomial.product(~Population.population_factor,rows,limit,slots,fixed,a),
    Polynomial.product(~Population.population_factor,rows,limit,slots,fixed,b),Laws.product(rows,limit,slots,fixed,b),
    Equal.cong(+List<Count.Term>,Polynomial.Polynomial,
      terms => Polynomial.product(~Population.population_factor,rows,limit,slots,fixed,Polynomial.append_row(slots,before,terms)),
      native,physical,same),next)

def advance(+rows: Nat,+limit: Nat,+slots: Nat,+fixed: +List<Count.Fixed>,+before: Polynomial.Polynomial,
  rest: Laws.ValidRows(1n+rows,fixed),
  resume: @+terms: +List<Count.Term> -> Laws.ValidRows(rows,fixed) ->
    {Polynomial.product(~Population.population_factor,rows,limit,slots,fixed,Polynomial.append_row(slots,before,terms)) ==
      Laws.product(rows,limit,slots,fixed,Polynomial.append_row(slots,before,terms)) : Polynomial.Polynomial}) ->
  {Polynomial.product(~Population.population_factor,1n+rows,limit,slots,fixed,before) ==
    Laws.product(1n+rows,limit,slots,fixed,before) : Polynomial.Polynomial}:
  (valid,remaining) = rest
  +physical = Laws.factor(limit,Laws.constraints(rows,fixed))
  append_exact(rows,limit,slots,fixed,before,Population.population_factor(limit,Count.row_at(fixed,rows)),physical,
    row_factor_exact(rows,limit,fixed,valid),resume(physical,remaining))

def Laws.codec_roof_physical_row_product(rows,limit,slots,fixed,before,valid):
  match rows:
    case 0n: {==}
    case 1n++k: advance(k,limit,slots,fixed,before,valid,
      terms => rest => Laws.codec_roof_physical_row_product(k,limit,slots,fixed,Polynomial.append_row(slots,before,terms),rest))
