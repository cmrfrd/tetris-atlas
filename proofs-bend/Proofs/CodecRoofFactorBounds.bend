import Base
import ../Tetris/CodecDigits.bend as Digits
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofBandDigitsLaws.bend as Normal
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as A
import ./CodecRoofBandCount.bend as Counts
import ./CodecRoofBandDigits.bend as DigitsProof
import ./CodecBinomial.bend as BinomialProof
import ./CodecBinomialLaws.bend as Binomial
import ./CodecRoofFactorBoundsLaws.bend as Laws

def free(row: Count.Row) -> Nat:
  Count.Row{_,spare} = row
  spare

def append_bounded(yes: Bool,no: Bool,row: Count.Row,+length: Nat,
  proof: {Nat.is_le(free(row),length) == True{} : Bool}) ->
  {Nat.is_le(free(Count.append_row(yes,no,row)),1n+length) == True{} : Bool}:
  match yes no row:
    case True{} _ Count.Row{_,+spare}: A.le_step(spare,length,proof)
    case False{} True{} Count.Row{_,+spare}: A.le_step(spare,length,proof)
    case False{} False{} Count.Row{_,_}: proof

def row_free(columns: +List<Count.Fixed>,+row: Nat) ->
  {Nat.is_le(free(Count.row_at(columns,row)),List.length(&2,Count.Fixed,columns)) == True{} : Bool}:
  match columns:
    case Nil{}: {==}
    case Con{Count.Fixed{ones,zeros},+tail}:
      +bit = U32.shln(1,row)
      append_bounded(U32.is_ne(U32.and(ones,bit),0),U32.is_ne(U32.and(zeros,bit),0),Count.row_at(tail,row),
        List.length(&2,Count.Fixed,tail),row_free(tail,row))

def kept(pass: Bool,+weight: Nat,checked: {Nat.is_le(weight,1716n) == True{} : Bool}) ->
  {Nat.is_le(Count.keep_weight(pass,weight),1716n) == True{} : Bool}:
  match pass:
    case False{}: {==}
    case True{}: checked

def insert_weight(+width: Nat,+filled: Nat,+holes: Nat,+residue: Nat,+weight: Nat,+tail: +List<Factors.Term>,
  bounded: {Nat.is_le(weight,1716n) == True{} : Bool},prior: Laws.Weights(1716n,Count.row_terms(width,filled,tail))) ->
  Laws.Weights(1716n,Count.row_terms(width,filled,Con{Factors.Monomial{holes,residue,weight},tail})):
  (kept(Count.allowed(width,filled,holes),weight,bounded),prior)

def written(+width: Nat,+filled: Nat,left: Nat,+picked: Nat,+spare: Nat,+height: Nat,+modulus: Nat,+holes: Nat,
  +prior: +List<Factors.Term>,+bound: {Nat.is_le(Nat.add(picked,spare),13n) == True{} : Bool},
  prior_ok: Laws.Weights(1716n,Count.row_terms(width,filled,prior))) ->
  Laws.Weights(1716n,Count.row_terms(width,filled,Binomial.weighted_fillings(left,picked,spare,height,modulus,holes,prior))):
  match left spare:
    case 0n +s:
      insert_weight(width,filled,holes,Nat.mod(Nat.sub(height,holes),modulus),Binomial.choices(picked,s),prior,
        Binomial.codec_binomial_catalog_factor_bounded(picked,s,bound),prior_ok)
    case 1n+k 0n:
      insert_weight(width,filled,holes,Nat.mod(Nat.sub(height,holes),modulus),Binomial.choices(picked,0n),prior,
        Binomial.codec_binomial_catalog_factor_bounded(picked,0n,bound),prior_ok)
    case 1n++k 1n++s:
      +weight = Binomial.choices(picked,1n+s)
      +residue = Nat.mod(Nat.sub(height,holes),modulus)
      +next : +List<Factors.Term> = Con{Factors.Monomial{holes,residue,weight},prior}
      written(width,filled,k,1n+picked,s,height,modulus,1n+holes,next,
        A.le_left(Nat.add(picked,1n+s),1n+Nat.add(picked,s),13n,A.add_succ(picked,s),bound),
        insert_weight(width,filled,holes,residue,weight,prior,Binomial.codec_binomial_catalog_factor_bounded(picked,1n+s,bound),prior_ok))

def factor(+width: Nat,row: Count.Row,bound: {Nat.is_le(free(row),13n) == True{} : Bool}) ->
  Laws.Weights(1716n,Count.factor(width,row)):
  Count.Row{+filled,+spare} = row
  +actual = Factors.write_terms(spare,0n,spare,0n,1n,[])
  +spec = Binomial.weighted_fillings(Nat.min(spare,Nat.sub(spare,0n)),0n,spare,0n,1n,0n,[])
  %Equal.sym(+List<Factors.Term>,actual,spec,Binomial.codec_factored_written_binomial_terms_exact(spare,0n,spare,0n,1n,[])) :
    Laws.Weights(1716n,Count.row_terms(width,filled,_))
  written(width,filled,Nat.min(spare,Nat.sub(spare,0n)),0n,spare,0n,1n,0n,[],bound,Unit{})

def Laws.codec_roof_row_factor_weight_bounded(columns,row,width,fits):
  +counts = Count.row_at(columns,row)
  +length = List.length(&2,Count.Fixed,columns)
  factor(width,counts,A.le_trans(free(counts),length,13n,row_free(columns,row),fits))

def native_call(+factor: Nat,+value: Digits.Number) ->
  {Digits.scale_weight(factor,value) == Digits.scale_weight_at(Digits.lower_quota(),Digits.upper_quota(),factor,value) : Digits.Number}:
  {==}

def room() -> {Nat.is_le(1716n,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())) == True{} : Bool}:
  {==}

def Laws.codec_roof_native_row_scale_normal(factor,value,small,ready):
  %Equal.sym(Digits.Number,Digits.scale_weight(factor,value),Digits.scale_weight_at(Digits.lower_quota(),Digits.upper_quota(),factor,value),
    native_call(factor,value)) : Normal.Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),_)
  DigitsProof.scale(Digits.lower_quota(),Digits.upper_quota(),factor,value,
    A.le_trans(factor,1716n,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),small,room()),ready)

def Laws.codec_roof_native_scale_value(factor,value):
  +base = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  %Equal.sym(Digits.Number,Digits.scale_weight(factor,value),Digits.scale_weight_at(Digits.lower_quota(),Digits.upper_quota(),factor,value),
    native_call(factor,value)) : {Values.value(base,_) == Nat.mul(factor,Values.value(base,value)) : Nat}
  Counts.weighted_value(Digits.lower_quota(),Digits.upper_quota(),factor,value)
