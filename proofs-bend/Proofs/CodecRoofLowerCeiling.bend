import Base
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as A
import ./CodecBinomial.bend as BinomialProof
import ./CodecBinomialLaws.bend as Binomial
import ./CodecRoofLowerCeilingLaws.bend as Laws
import ./CodecRoofPhysicalRow.bend as RowProof
import ./CodecRoofPhysicalRowLaws.bend as Row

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
