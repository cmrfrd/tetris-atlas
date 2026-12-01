import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayUpdate.bend as View
import ./CodecRoofEmitBounds.bend as BoundsProof
import ./CodecRoofEmitBoundsLaws.bend as Bounds
import ./CodecRoofEmitLaws.bend as Emit
import ./CodecRoofJointBudget.bend as BudgetProof
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofNativePrefix.bend as Prefix
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofSpectrumShape.bend as ShapeProof
import ./CodecRoofSpectrumShapeLaws.bend as Shape
import ./CodecRoofTermSelect.bend as SelectProof
import ./CodecRoofTermSelectLaws.bend as Sparse
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofUpperWords.bend as WordsProof
import ./CodecRoofUpperWordsLaws.bend as Words
import ./Equality.bend as Eq
import ./CodecRoofLayoutWeightLaws.bend as Laws

def same_count(query: Raw.Query,-table: Array<Nat>,+left: Nat,+right: Nat,
  a: Raw.Ready(query,left,table),b: Raw.Ready(query,right,table)) -> {left == right : Nat}:
  match query:
    case Raw.Query{_,+read,_,_}:
      (_,x) = a
      (_,y) = b
      -n = Raw.read_count(read,table)
      Equal.trans(Nat,left,n,right,Equal.sym(Nat,n,left,x),y)

def change_count(~mass: Digits.Number -> Nat,+holes: Nat,+odd: Bool,+spectrum: Merge.Spectrum,+old: Nat,+new: Nat,
  same: {old == new : Nat},proof: Sparse.BinMass(~mass,holes,odd,old,spectrum)) ->
  Sparse.BinMass(~mass,holes,odd,new,spectrum):
  %same : Sparse.BinMass(~mass,holes,odd,_,spectrum)
  proof

def Laws.codec_roof_packed_bin_counts_layouts(mass,prefix,depth,allowance,cap,holes,odd,fuel,reference,packed):
  +address = Laws.address(holes,odd)
  +query = Laws.query(cap,holes,odd)
  +slots = Upper.spectrum_slots(cap)
  +bits = Raw.depth(query)
  +small = Eq.and_left(Nat.is_le(bits,8n),Nat.is_le(slots,Bits.word_range(bits)),Bounds.codec_roof_histogram_allocation(cap))
  +direct = Laws.direct(prefix,cap,holes,odd)
  +layout_count = Laws.size(prefix,cap,holes,odd)
  change_count(~mass,holes,odd,Prefix.spectrum(prefix,depth,allowance,cap,fuel),direct,layout_count,
    same_count(query,Prefix.reference(prefix,cap),direct,layout_count,reference,
      Words.codec_roof_prefix_upper_histogram_word_list(prefix,cap,address,Frontier.compile(),A.le_trans(bits,8n,31n,small,{==}))),
    packed)

def align(~mass: Digits.Number -> Nat,+prefix: +List<Bool>,+model: Polynomial.Polynomial,+area: Nat,+cap: Nat,+modulus: Nat,
  +holes: Nat,+odd: Bool,value: Digits.Number,+rest: +List<Band.Upper>,+prior: Nat,
  +zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  exact: {mass(value) == Laws.size(prefix,cap,holes,odd) : Nat},
  before: {Budget.total(~mass,model,area,cap,modulus,rest) == prior : Nat}) ->
  {Budget.total(~mass,model,area,cap,modulus,Terms.add_label(holes,odd,value,rest)) ==
    Laws.add_layouts(prefix,model,area,cap,modulus,holes,odd,prior) : Nat}:
  match value:
    case Digits.NumberZero{}:
      +weight = Laws.weight(model,area,cap,modulus,holes,odd)
      +size = Laws.size(prefix,cap,holes,odd)
      +to_size = Equal.trans(Nat,0n,mass(Digits.NumberZero{}),size,Equal.sym(Nat,mass(Digits.NumberZero{}),0n,zero),exact)
      Equal.trans(Nat,Budget.total(~mass,model,area,cap,modulus,rest),prior,Nat.add(Nat.mul(size,weight),prior),before,
        Equal.cong(Nat,Nat,n => Nat.add(Nat.mul(n,weight),prior),0n,size,to_size))
    case Digits.NumberDigit{+low,+high}:
      +weight = Laws.weight(model,area,cap,modulus,holes,odd)
      +old = Nat.mul(mass(Digits.NumberDigit{low,high}),weight)
      +new = Nat.mul(Laws.size(prefix,cap,holes,odd),weight)
      +tail = Budget.total(~mass,model,area,cap,modulus,rest)
      Equal.trans(Nat,Nat.add(old,tail),Nat.add(old,prior),Nat.add(new,prior),
        Equal.cong(Nat,Nat,n => Nat.add(old,n),tail,prior,before),
        Equal.cong(Nat,Nat,n => Nat.add(Nat.mul(n,weight),prior),mass(Digits.NumberDigit{low,high}),Laws.size(prefix,cap,holes,odd),exact))

def paired_read(~mass: Digits.Number -> Nat,~prefix: +List<Bool>,~cap: Nat,~tree: View.Tree<Digits.Number>,
  ~labels: @+holes: Nat -> @+odd: Bool -> @+within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool} ->
    {mass(Sparse.lookup(holes,odd,Terms.paired_terms(1n+Terms.max_holes(cap),tree,0n,[]))) == Laws.size(prefix,cap,holes,odd) : Nat},
  +holes: Nat,+odd: Bool,+within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool}) ->
  {mass(Terms.at(tree,Emit.slot(holes,odd))) == Laws.size(prefix,cap,holes,odd) : Nat}:
  +slot = Terms.at(tree,Emit.slot(holes,odd))
  +observed = Sparse.lookup(holes,odd,Terms.paired_terms(1n+Terms.max_holes(cap),tree,0n,[]))
  Equal.trans(Nat,mass(slot),mass(observed),Laws.size(prefix,cap,holes,odd),
    Equal.cong(Digits.Number,Nat,mass,slot,observed,Equal.sym(Digits.Number,observed,slot,SelectProof.find_label(tree,cap,holes,odd,within))),
    labels(holes,odd,within))

def sum_pairs(~mass: Digits.Number -> Nat,~prefix: +List<Bool>,~cap: Nat,~tree: View.Tree<Digits.Number>,
  ~labels: @+holes: Nat -> @+odd: Bool -> @+within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool} ->
    {mass(Sparse.lookup(holes,odd,Terms.paired_terms(1n+Terms.max_holes(cap),tree,0n,[]))) == Laws.size(prefix,cap,holes,odd) : Nat},
  +model: Polynomial.Polynomial,+area: Nat,+modulus: Nat,count: Nat,+holes: Nat,+rest: +List<Band.Upper>,+prior: Nat,
  +range: {Nat.is_le(Nat.add(count,holes),1n+Terms.max_holes(cap)) == True{} : Bool},
  +zero: {mass(Digits.NumberZero{}) == 0n : Nat},equal: {Budget.total(~mass,model,area,cap,modulus,rest) == prior : Nat}) ->
  {Budget.total(~mass,model,area,cap,modulus,Terms.paired_terms(count,tree,holes,rest)) ==
    Laws.layout_total(prefix,model,area,cap,modulus,count,holes,prior) : Nat}:
  match count:
    case 0n: equal
    case 1n++k:
      +top = Terms.max_holes(cap)
      +within = A.le_trans(holes,Nat.add(k,holes),top,A.add_right(0n,k,holes,A.zero_le(k)),range)
      +next = A.le_left(1n+Nat.add(k,holes),Nat.add(k,1n+holes),1n+top,
        Equal.sym(Nat,Nat.add(k,1n+holes),1n+Nat.add(k,holes),A.add_succ(k,holes)),range)
      +even_value = Terms.at(tree,Emit.slot(holes,False{}))
      +odd_value = Terms.at(tree,Emit.slot(holes,True{}))
      +partial = Terms.add_label(holes,False{},even_value,rest)
      +subtotal = Laws.add_layouts(prefix,model,area,cap,modulus,holes,False{},prior)
      +new_prior = Laws.add_layouts(prefix,model,area,cap,modulus,holes,True{},subtotal)
      sum_pairs(~mass,~prefix,~cap,~tree,~labels,model,area,modulus,k,1n+holes,Terms.add_bucket_pair(tree,holes,rest),new_prior,next,zero,
        align(~mass,prefix,model,area,cap,modulus,holes,True{},odd_value,partial,subtotal,zero,
          paired_read(~mass,~prefix,~cap,~tree,~labels,holes,True{},within),
          align(~mass,prefix,model,area,cap,modulus,holes,False{},even_value,rest,prior,zero,
            paired_read(~mass,~prefix,~cap,~tree,~labels,holes,False{},within),equal)))

def to_pairs(~mass: Digits.Number -> Nat,~prefix: +List<Bool>,~cap: Nat,
  ~actual: Merge.Spectrum,~counts: Laws.Held(~mass,~prefix,~cap,~actual),
  +terms: +List<Band.Upper>,+remaining: Nat,+peak: Merge.Sizes,+tree: View.Tree<Digits.Number>,
  same: {actual == Merge.Closed{terms,remaining,peak} : Merge.Spectrum},
  named: {terms == Terms.paired_terms(1n+Terms.max_holes(cap),tree,0n,[]) : +List<Band.Upper>},
  +holes: Nat,+odd: Bool,+within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool}) ->
  {mass(Sparse.lookup(holes,odd,Terms.paired_terms(1n+Terms.max_holes(cap),tree,0n,[]))) == Laws.size(prefix,cap,holes,odd) : Nat}:
  +size = Laws.size(prefix,cap,holes,odd)
  +words = Terms.paired_terms(1n+Terms.max_holes(cap),tree,0n,[])
  %Equal.trans(Merge.Spectrum,actual,Merge.Closed{terms,remaining,peak},Merge.Closed{words,remaining,peak},same,
    Equal.cong(+List<Band.Upper>,Merge.Spectrum,items => Merge.Closed{items,remaining,peak},terms,words,named)) :
    Sparse.BinMass(~mass,holes,odd,size,_)
  counts(holes,odd,within)

def closed_weight(~mass: Digits.Number -> Nat,~prefix: +List<Bool>,~cap: Nat,
  ~actual: Merge.Spectrum,~counts: Laws.Held(~mass,~prefix,~cap,~actual),
  +model: Polynomial.Polynomial,+area: Nat,+modulus: Nat,+terms: +List<Band.Upper>,+remaining: Nat,+peak: Merge.Sizes,
  +zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  +same: {actual == Merge.Closed{terms,remaining,peak} : Merge.Spectrum},
  evidence: Shape.Shape(cap,Merge.Closed{terms,remaining,peak})) ->
  Laws.Agrees(~mass,prefix,model,area,cap,modulus,Merge.Closed{terms,remaining,peak}):
  (+tree,+named) = evidence
  +limit : Nat = 1n+Terms.max_holes(cap)
  +paired = Terms.paired_terms(limit,tree,0n,[])
  +expected = Laws.layout_total(prefix,model,area,cap,modulus,limit,0n,0n)
  +range = A.le_left(limit,Nat.add(limit,0n),limit,Equal.sym(Nat,Nat.add(limit,0n),limit,A.add_zero(limit)),A.le_refl(limit))
  Equal.trans(Nat,Budget.total(~mass,model,area,cap,modulus,terms),Budget.total(~mass,model,area,cap,modulus,paired),expected,
    Equal.cong(+List<Band.Upper>,Nat,Budget.total(~mass,model,area,cap,modulus),terms,paired,named),
    sum_pairs(~mass,~prefix,~cap,~tree,~(holes => odd => within =>
      to_pairs(~mass,~prefix,~cap,~actual,~counts,terms,remaining,peak,tree,same,named,holes,odd,within)),
      model,area,modulus,limit,0n,[],0n,range,zero,{==}))

def completed(~mass: Digits.Number -> Nat,~prefix: +List<Bool>,~cap: Nat,
  ~actual: Merge.Spectrum,~counts: Laws.Held(~mass,~prefix,~cap,~actual),
  +model: Polynomial.Polynomial,+area: Nat,+modulus: Nat,+zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  spectrum: Merge.Spectrum,same: {actual == spectrum : Merge.Spectrum},shape: Shape.Shape(cap,spectrum)) ->
  Laws.Agrees(~mass,prefix,model,area,cap,modulus,spectrum):
  match spectrum:
    case Merge.Cutoff{_,_}: Unit{}
    case Merge.Closed{terms,remaining,peak}: closed_weight(~mass,~prefix,~cap,~actual,~counts,model,area,modulus,terms,remaining,peak,zero,same,shape)

def packed_layout_count(~mass: Digits.Number -> Nat,~prefix: +List<Bool>,~depth: Nat,~allowance: Nat,~cap: Nat,~fuel: Nat,
  ~reference: Laws.ReferenceCounts(~prefix,~cap),~packed: Laws.PackedCounts(~mass,~prefix,~cap,~Prefix.spectrum(prefix,depth,allowance,cap,fuel)),
  +holes: Nat,+odd: Bool,+within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool}) ->
  Sparse.BinMass(~mass,holes,odd,Laws.size(prefix,cap,holes,odd),Prefix.spectrum(prefix,depth,allowance,cap,fuel)):
  Laws.codec_roof_packed_bin_counts_layouts(~mass,prefix,depth,allowance,cap,holes,odd,fuel,
    reference(holes,odd,within),packed(holes,odd,within))

def Laws.codec_roof_packed_joint_layout_total(mass,prefix,depth,allowance,cap,fuel,reference,packed,model,area,modulus,zero):
  completed(~mass,~prefix,~cap,~Prefix.spectrum(prefix,depth,allowance,cap,fuel),
    ~packed_layout_count(~mass,~prefix,~depth,~allowance,~cap,~fuel,~reference,~packed),model,area,modulus,zero,
    Prefix.spectrum(prefix,depth,allowance,cap,fuel),{==},
    Shape.codec_roof_scheduler_spectrum_shape(~Merge.scan_layer(~Weights.add,~Merge.key),~Merge.key,
      Upper.columns(Upper.masks(10n,prefix)),Merge.layout_limited(depth,allowance),cap,fuel,Frontier.compile()))

def Laws.codec_roof_layout_receipt(mass,prefix,model,area,cap,modulus,fuel,spectrum,report,weighted,native):
  match spectrum:
    case Merge.Cutoff{_,_}: native
    case Merge.Closed{+terms,_,_}:
      (+value,(done,known)) = native
      (value,(done,Equal.trans(Nat,mass(value),Budget.total(~mass,model,area,cap,modulus,terms),
        Laws.layout_total(prefix,model,area,cap,modulus,1n+Terms.max_holes(cap),0n,0n),known,weighted)))
