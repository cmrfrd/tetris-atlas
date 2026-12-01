import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofMerge.bend as Merge
import ./Arithmetic.bend as A
import ./CodecArrayUpdate.bend as View
import ./CodecRoofDot.bend as Dot
import ./CodecRoofEmitLaws.bend as Emit
import ./CodecRoofJointBudget.bend as BudgetProof
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofSpectrumShapeLaws.bend as Shape
import ./CodecRoofSpectrumShape.bend as ShapeProof
import ./CodecRoofSparseWeightLaws.bend as Laws
import ./CodecRoofTermSelect.bend as SelectProof
import ./CodecRoofTermSelectLaws.bend as Sparse
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofWeightedTerm.bend as Term

def paired_read(~D: Data,~mass: Digits.Number -> Nat,~count: Dot.Labels(~D),~query: Laws.Query<D>,~tree: View.Tree<Digits.Number>,
  ~labels: @+holes: Nat -> @+odd: Bool -> @+within: {Nat.is_le(holes,Terms.max_holes(Laws.cap(~D,query))) == True{} : Bool} ->
    {mass(Sparse.lookup(holes,odd,Terms.paired_terms(1n+Terms.max_holes(Laws.cap(~D,query)),tree,0n,[]))) == Laws.bin(~D,~count,query,holes,odd) : Nat},
  +holes: Nat,+odd: Bool,+within: {Nat.is_le(holes,Terms.max_holes(Laws.cap(~D,query))) == True{} : Bool}) ->
  {mass(Terms.at(tree,Emit.slot(holes,odd))) == Laws.bin(~D,~count,query,holes,odd) : Nat}:
  +slot = Terms.at(tree,Emit.slot(holes,odd))
  +observed = Sparse.lookup(holes,odd,Terms.paired_terms(1n+Terms.max_holes(Laws.cap(~D,query)),tree,0n,[]))
  Equal.trans(Nat,mass(slot),mass(observed),Laws.bin(~D,~count,query,holes,odd),
    Equal.cong(Digits.Number,Nat,mass,slot,observed,Equal.sym(Digits.Number,observed,slot,SelectProof.find_label(tree,Laws.cap(~D,query),holes,odd,within))),
    labels(holes,odd,within))

def sum_pairs(~D: Data,~mass: Digits.Number -> Nat,~count: Dot.Labels(~D),~query: Laws.Query<D>,~tree: View.Tree<Digits.Number>,
  ~labels: @+holes: Nat -> @+odd: Bool -> @+within: {Nat.is_le(holes,Terms.max_holes(Laws.cap(~D,query))) == True{} : Bool} ->
    {mass(Sparse.lookup(holes,odd,Terms.paired_terms(1n+Terms.max_holes(Laws.cap(~D,query)),tree,0n,[]))) == Laws.bin(~D,~count,query,holes,odd) : Nat},
  remaining: Nat,+holes: Nat,+rest: +List<Band.Upper>,+prior: Nat,
  +range: {Nat.is_le(Nat.add(remaining,holes),1n+Terms.max_holes(Laws.cap(~D,query))) == True{} : Bool},
  +zero: {mass(Digits.NumberZero{}) == 0n : Nat},equal: {Laws.term_sum(~D,~mass,query,rest) == prior : Nat}) ->
  {Laws.term_sum(~D,~mass,query,Terms.paired_terms(remaining,tree,holes,rest)) ==
    Laws.readout(~D,~count,query,remaining,holes,prior) : Nat}:
  match remaining:
    case 0n: equal
    case 1n++k:
      +cap = Laws.cap(~D,query)
      +model = Laws.model(~D,query)
      +area = Laws.area(~D,query)
      +modulus = Laws.modulus(~D,query)
      +top = Terms.max_holes(cap)
      +within = A.le_trans(holes,Nat.add(k,holes),top,A.add_right(0n,k,holes,A.zero_le(k)),range)
      +next = A.le_left(1n+Nat.add(k,holes),Nat.add(k,1n+holes),1n+top,
        Equal.sym(Nat,Nat.add(k,1n+holes),1n+Nat.add(k,holes),A.add_succ(k,holes)),range)
      +even_value = Terms.at(tree,Emit.slot(holes,False{}))
      +odd_value = Terms.at(tree,Emit.slot(holes,True{}))
      +partial = Terms.add_label(holes,False{},even_value,rest)
      +subtotal = Nat.add(Nat.mul(Laws.bin(~D,~count,query,holes,False{}),Laws.weight(~D,query,holes,False{})),prior)
      +new_prior = Nat.add(Nat.mul(Laws.bin(~D,~count,query,holes,True{}),Laws.weight(~D,query,holes,True{})),subtotal)
      sum_pairs(~D,~mass,~count,~query,~tree,~labels,k,1n+holes,Terms.add_bucket_pair(tree,holes,rest),new_prior,next,zero,
        Term.add_label(~mass,Laws.bin(~D,~count,query,holes,True{}),model,area,cap,modulus,holes,True{},odd_value,partial,subtotal,zero,
          paired_read(~D,~mass,~count,~query,~tree,~labels,holes,True{},within),
          Term.add_label(~mass,Laws.bin(~D,~count,query,holes,False{}),model,area,cap,modulus,holes,False{},even_value,rest,prior,zero,
            paired_read(~D,~mass,~count,~query,~tree,~labels,holes,False{},within),equal)))

def to_pairs(~D: Data,~mass: Digits.Number -> Nat,~count: Dot.Labels(~D),~query: Laws.Query<D>,
  ~actual: Merge.Spectrum,~counts: Laws.Held(~D,~mass,~count,~query,~actual),
  +terms: +List<Band.Upper>,+remaining: Nat,+peak: Merge.Sizes,+tree: View.Tree<Digits.Number>,
  same: {actual == Merge.Closed{terms,remaining,peak} : Merge.Spectrum},
  named: {terms == Terms.paired_terms(1n+Terms.max_holes(Laws.cap(~D,query)),tree,0n,[]) : +List<Band.Upper>},
  +holes: Nat,+odd: Bool,+within: {Nat.is_le(holes,Terms.max_holes(Laws.cap(~D,query))) == True{} : Bool}) ->
  {mass(Sparse.lookup(holes,odd,Terms.paired_terms(1n+Terms.max_holes(Laws.cap(~D,query)),tree,0n,[]))) == Laws.bin(~D,~count,query,holes,odd) : Nat}:
  +size = Laws.bin(~D,~count,query,holes,odd)
  +words = Terms.paired_terms(1n+Terms.max_holes(Laws.cap(~D,query)),tree,0n,[])
  %Equal.trans(Merge.Spectrum,actual,Merge.Closed{terms,remaining,peak},Merge.Closed{words,remaining,peak},same,
    Equal.cong(+List<Band.Upper>,Merge.Spectrum,items => Merge.Closed{items,remaining,peak},terms,words,named)) :
    Sparse.BinMass(~mass,holes,odd,size,_)
  counts(holes,odd,within)

def closed_weight(~D: Data,~mass: Digits.Number -> Nat,~count: Dot.Labels(~D),~query: Laws.Query<D>,
  ~actual: Merge.Spectrum,~counts: Laws.Held(~D,~mass,~count,~query,~actual),
  +terms: +List<Band.Upper>,+remaining: Nat,+peak: Merge.Sizes,
  +zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  +same: {actual == Merge.Closed{terms,remaining,peak} : Merge.Spectrum},
  evidence: Shape.Shape(Laws.cap(~D,query),Merge.Closed{terms,remaining,peak})) ->
  Laws.Agrees(~D,~mass,~count,query,Merge.Closed{terms,remaining,peak}):
  (+tree,+named) = evidence
  +limit : Nat = 1n+Terms.max_holes(Laws.cap(~D,query))
  +paired = Terms.paired_terms(limit,tree,0n,[])
  +expected = Laws.readout(~D,~count,query,limit,0n,0n)
  +range = A.le_left(limit,Nat.add(limit,0n),limit,Equal.sym(Nat,Nat.add(limit,0n),limit,A.add_zero(limit)),A.le_refl(limit))
  Equal.trans(Nat,Laws.term_sum(~D,~mass,query,terms),Laws.term_sum(~D,~mass,query,paired),expected,
    Equal.cong(+List<Band.Upper>,Nat,Laws.term_sum(~D,~mass,query),terms,paired,named),
    sum_pairs(~D,~mass,~count,~query,~tree,~(holes => odd => within =>
      to_pairs(~D,~mass,~count,~query,~actual,~counts,terms,remaining,peak,tree,same,named,holes,odd,within)),
      limit,0n,[],0n,range,zero,{==}))

def completed(~D: Data,~mass: Digits.Number -> Nat,~count: Dot.Labels(~D),~query: Laws.Query<D>,
  ~actual: Merge.Spectrum,~counts: Laws.Held(~D,~mass,~count,~query,~actual),
  +zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  spectrum: Merge.Spectrum,same: {actual == spectrum : Merge.Spectrum},shape: Shape.Shape(Laws.cap(~D,query),spectrum)) ->
  Laws.Agrees(~D,~mass,~count,query,spectrum):
  match spectrum:
    case Merge.Cutoff{_,_}: Unit{}
    case Merge.Closed{terms,remaining,peak}: closed_weight(~D,~mass,~count,~query,~actual,~counts,terms,remaining,peak,zero,same,shape)

def Laws.codec_roof_sparse_weighted_readout(D,mass,count,query,actual,known,zero,spectrum,same,shaped):
  completed(~D,~mass,~count,~query,~actual,~known,zero,spectrum,same,shaped)
