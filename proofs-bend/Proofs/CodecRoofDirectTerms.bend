import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayUpdate.bend as View
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofDirectTermsLaws.bend as Laws
import ./CodecRoofEmitBounds.bend as BoundsProof
import ./CodecRoofEmitBoundsLaws.bend as Bounds
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLayoutWeight.bend as LayoutProof
import ./CodecRoofLayoutWeightLaws.bend as Weighted
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofNativePrefix.bend as Prefix
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofReferenceTerms.bend as RefProof
import ./CodecRoofReferenceTermsLaws.bend as Ref
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofUpperWords.bend as WordsProof
import ./CodecRoofUpperWordsLaws.bend as Words
import ./Equality.bend as Eq

def tree_read(+tree: View.Tree<Nat>,+address: Nat) ->
  {Raw.read_count(U32.from_nat(address),View.build(Nat,tree)) == Ref.at(tree,address) : Nat}:
  Equal.cong(Array<Nat> & Nat,Nat,Raw.amount,
    Array.get(Nat,View.build(Nat,tree),U32.from_nat(address)),(View.build(Nat,tree),Ref.at(tree,address)),RefProof.read_exact(tree,address))

def copy_count(+prefix: +List<Bool>,+cap: Nat,+tree: View.Tree<Nat>,
  +table: {View.build(Nat,tree) == Prefix.reference(prefix,cap) : Array<Nat>},+holes: Nat,+odd: Bool,
  witness: Raw.Ready(Weighted.query(cap,holes,odd),Weighted.size(prefix,cap,holes,odd),Prefix.reference(prefix,cap))) ->
  {Ref.at(tree,Bucket.slot(holes,odd)) == Weighted.size(prefix,cap,holes,odd) : Nat}:
  (_,read) = witness
  +slot = Bucket.slot(holes,odd)
  +addr = U32.from_nat(slot)
  +native = Raw.read_count(addr,Prefix.reference(prefix,cap))
  +copied = Raw.read_count(addr,View.build(Nat,tree))
  +at = Ref.at(tree,slot)
  Equal.trans(Nat,at,copied,Weighted.size(prefix,cap,holes,odd),
    Equal.sym(Nat,copied,at,tree_read(tree,slot)),
    Equal.trans(Nat,copied,native,Weighted.size(prefix,cap,holes,odd),
      Equal.cong(Array<Nat>,Nat,Raw.read_count(addr),View.build(Nat,tree),Prefix.reference(prefix,cap),table),read))

def label_count(+prefix: +List<Bool>,+cap: Nat,+tree: View.Tree<Nat>,
  +table: {View.build(Nat,tree) == Prefix.reference(prefix,cap) : Array<Nat>},+holes: Nat,+odd: Bool) ->
  {Ref.at(tree,Bucket.slot(holes,odd)) == Weighted.size(prefix,cap,holes,odd) : Nat}:
  +depth = Raw.depth(Weighted.query(cap,holes,odd))
  +slots = Upper.spectrum_slots(cap)
  +small = Eq.and_left(Nat.is_le(depth,8n),Nat.is_le(slots,Bits.word_range(depth)),Bounds.codec_roof_histogram_allocation(cap))
  copy_count(prefix,cap,tree,table,holes,odd,
    Words.codec_roof_prefix_upper_histogram_word_list(prefix,cap,Weighted.address(holes,odd),Frontier.compile(),
      A.le_trans(depth,8n,31n,small,{==})))

def term(~mass: Digits.Number -> Nat,~base: Nat,~exact: Sum.PositiveLift(~mass,~(n => Digits.from_nat_at(base,n))),
  +prefix: +List<Bool>,+model: Polynomial.Polynomial,+area: Nat,+cap: Nat,+modulus: Nat,+holes: Nat,+odd: Bool,
  amount: Nat,+rest: +List<Band.Upper>,+prior: Nat,
  counted: {amount == Weighted.size(prefix,cap,holes,odd) : Nat},
  before: {Budget.total(~mass,model,area,cap,modulus,rest) == prior : Nat}) ->
  {Budget.total(~mass,model,area,cap,modulus,Ref.add_label(~Digits.from_nat_at,base,holes,odd,amount,rest)) ==
    Weighted.add_layouts(prefix,model,area,cap,modulus,holes,odd,prior) : Nat}:
  match amount:
    case 0n:
      +weight = Weighted.weight(model,area,cap,modulus,holes,odd)
      +size = Weighted.size(prefix,cap,holes,odd)
      +count_from = Budget.total(~mass,model,area,cap,modulus,rest)
      Equal.trans(Nat,count_from,prior,Nat.add(Nat.mul(size,weight),prior),before,
        Equal.cong(Nat,Nat,n => Nat.add(Nat.mul(n,weight),prior),0n,size,counted))
    case 1n++k:
      +weight = Weighted.weight(model,area,cap,modulus,holes,odd)
      +size = Weighted.size(prefix,cap,holes,odd)
      +count_from = Budget.total(~mass,model,area,cap,modulus,rest)
      +mass_found = mass(Digits.from_nat_at(base,1n+k))
      +units = Equal.trans(Nat,mass_found,1n+k,size,exact(k),counted)
      Equal.trans(Nat,Nat.add(Nat.mul(mass_found,weight),count_from),Nat.add(Nat.mul(mass_found,weight),prior),
        Nat.add(Nat.mul(size,weight),prior),
        Equal.cong(Nat,Nat,n => Nat.add(Nat.mul(mass_found,weight),n),count_from,prior,before),
        Equal.cong(Nat,Nat,n => Nat.add(Nat.mul(n,weight),prior),mass_found,size,units))

def pairs(~mass: Digits.Number -> Nat,~base: Nat,~exact: Sum.PositiveLift(~mass,~(n => Digits.from_nat_at(base,n))),
  +prefix: +List<Bool>,+model: Polynomial.Polynomial,+area: Nat,+cap: Nat,+modulus: Nat,
  +tree: View.Tree<Nat>,+table: {View.build(Nat,tree) == Prefix.reference(prefix,cap) : Array<Nat>},
  count: Nat,+holes: Nat,+rest: +List<Band.Upper>,+prior: Nat,
  before: {Budget.total(~mass,model,area,cap,modulus,rest) == prior : Nat}) ->
  {Budget.total(~mass,model,area,cap,modulus,Ref.paired_terms(~Digits.from_nat_at,base,count,tree,holes,rest)) ==
    Weighted.layout_total(prefix,model,area,cap,modulus,count,holes,prior) : Nat}:
  match count:
    case 0n: before
    case 1n+k:
      +first = Ref.at(tree,Bucket.slot(holes,False{}))
      +second = Ref.at(tree,Bucket.slot(holes,True{}))
      +more = Ref.add_label(~Digits.from_nat_at,base,holes,False{},first,rest)
      +seen = Weighted.add_layouts(prefix,model,area,cap,modulus,holes,False{},prior)
      +next = Weighted.add_layouts(prefix,model,area,cap,modulus,holes,True{},seen)
      pairs(~mass,~base,~exact,prefix,model,area,cap,modulus,tree,table,k,1n+holes,Ref.pair(~Digits.from_nat_at,base,tree,holes,rest),next,
        term(~mass,~base,~exact,prefix,model,area,cap,modulus,holes,True{},second,more,seen,label_count(prefix,cap,tree,table,holes,True{}),
          term(~mass,~base,~exact,prefix,model,area,cap,modulus,holes,False{},first,rest,prior,label_count(prefix,cap,tree,table,holes,False{}),before)))

def name_spectrum(+base: Nat,+prefix: +List<Bool>,+cap: Nat,
  view: Ref.ReferenceView(~Digits.from_nat_at,base,Prefix.reference(prefix,cap),cap)) ->
  Laws.SpectrumView(base,prefix,cap):
  (+tree,(table,labels)) = view
  (tree,(table,labels))

def Laws.codec_roof_direct_upper_view(base,prefix,cap):
  name_spectrum(base,prefix,cap,Ref.codec_roof_reference_view(~Digits.from_nat_at,base,Prefix.reference(prefix,cap),cap))

def weighted_view(~mass: Digits.Number -> Nat,~base: Nat,~exact: Sum.PositiveLift(~mass,~(n => Digits.from_nat_at(base,n))),
  +prefix: +List<Bool>,+model: Polynomial.Polynomial,+area: Nat,+cap: Nat,+modulus: Nat,
  view: Laws.SpectrumView(base,prefix,cap)) ->
  {Budget.total(~mass,model,area,cap,modulus,Laws.terms(base,prefix,cap)) ==
    Weighted.layout_total(prefix,model,area,cap,modulus,1n+Terms.max_holes(cap),0n,0n) : Nat}:
  (+tree,(table,labels)) = view
  +count : Nat = 1n+Terms.max_holes(cap)
  +paired = Ref.paired_terms(~Digits.from_nat_at,base,count,tree,0n,[])
  Equal.trans(Nat,Budget.total(~mass,model,area,cap,modulus,Laws.terms(base,prefix,cap)),Budget.total(~mass,model,area,cap,modulus,paired),
    Weighted.layout_total(prefix,model,area,cap,modulus,count,0n,0n),
    Equal.cong(+List<Band.Upper>,Nat,Budget.total(~mass,model,area,cap,modulus),Laws.terms(base,prefix,cap),paired,labels),
    pairs(~mass,~base,~exact,prefix,model,area,cap,modulus,tree,table,count,0n,[],0n,{==}))

def Laws.codec_roof_direct_upper_weights(mass,base,lift_exact,prefix,model,area,cap,modulus):
  weighted_view(~mass,~base,~lift_exact,prefix,model,area,cap,modulus,Laws.codec_roof_direct_upper_view(base,prefix,cap))
