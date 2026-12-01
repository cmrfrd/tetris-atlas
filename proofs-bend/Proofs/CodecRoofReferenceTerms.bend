import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecArrayUpdate.bend as View
import ./CodecArrayUpdateLaws.bend as ArrayModel
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofTerms.bend as Native
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofReferenceTermsLaws.bend as Laws

def read(+tree: View.Tree<Nat>,+index: Nat,
  witness: View.ReadAt(Nat,View.build(Nat,tree),ArrayModel.extent(Nat,View.build(Nat,tree)),U32.from_nat(index))) ->
  {Array.get(Nat,View.build(Nat,tree),U32.from_nat(index)) == (View.build(Nat,tree),Laws.at(tree,index)) : Array<Nat> & Nat}:
  (+value,(native,model)) = witness
  Equal.trans(Array<Nat> & Nat,Array.get(Nat,View.build(Nat,tree),U32.from_nat(index)),(View.build(Nat,tree),value),(View.build(Nat,tree),Laws.at(tree,index)),
    native,Equal.cong(Nat,Array<Nat> & Nat,n => (View.build(Nat,tree),n),value,Laws.at(tree,index),
      Equal.sym(Nat,Laws.at(tree,index),value,model)))

def read_exact(+tree: View.Tree<Nat>,+index: Nat) ->
  {Array.get(Nat,View.build(Nat,tree),U32.from_nat(index)) == (View.build(Nat,tree),Laws.at(tree,index)) : Array<Nat> & Nat}:
  read(tree,index,View.native_read_at_known_size(Nat,View.build(Nat,tree),ArrayModel.extent(Nat,View.build(Nat,tree)),U32.from_nat(index),View.size_matches(Nat,View.build(Nat,tree))))

def include_at(~lift: Nat -> Nat -> Digits.Number,+base: Nat,+holes: Nat,+odd: Bool,amount: Nat,+more: +List<Band.Upper>) ->
  {Upper.include_term(~lift,base,amount,Bucket.slot(holes,odd),more) == Laws.add_label(~lift,base,holes,odd,amount,more) : +List<Band.Upper>}:
  match amount:
    case 0n: {==}
    case 1n++k:
      Equal.cong(Nat & Nat,+List<Band.Upper>,label => Upper.labeled_term(lift(base,1n+k),label,more),
        Nat.divmod(Bucket.slot(holes,odd),2n),(holes,Terms.parity(odd)),Native.divmod_bucket(holes,odd))

def raw_terms(~lift: Nat -> Nat -> Digits.Number,+base: Nat,left: Nat,+tree: View.Tree<Nat>,+slot: Nat,+more: +List<Band.Upper>) -> +List<Band.Upper>:
  match left:
    case 0n: Upper.include_term(~lift,base,Laws.at(tree,slot),slot,more)
    case 1n+k: raw_terms(~lift,base,k,tree,1n+slot,Upper.include_term(~lift,base,Laws.at(tree,slot),slot,more))

def native_terms_exact(~lift: Nat -> Nat -> Digits.Number,+base: Nat,left: Nat,+tree: View.Tree<Nat>,+slot: Nat,+more: +List<Band.Upper>) ->
  {Upper.terms_with(~lift,base,left,slot,Array.get(Nat,View.build(Nat,tree),U32.from_nat(slot)),more) == raw_terms(~lift,base,left,tree,slot,more) : +List<Band.Upper>}:
  match left:
    case 0n:
      Equal.cong(Array<Nat> & Nat,+List<Band.Upper>,pair => Upper.terms_with(~lift,base,0n,slot,pair,more),
        Array.get(Nat,View.build(Nat,tree),U32.from_nat(slot)),(View.build(Nat,tree),Laws.at(tree,slot)),read_exact(tree,slot))
    case 1n++k:
      +head = Laws.at(tree,slot)
      +after = Upper.include_term(~lift,base,head,slot,more)
      Equal.trans(+List<Band.Upper>,Upper.terms_with(~lift,base,1n+k,slot,Array.get(Nat,View.build(Nat,tree),U32.from_nat(slot)),more),
        Upper.terms_with(~lift,base,1n+k,slot,(View.build(Nat,tree),head),more),raw_terms(~lift,base,k,tree,1n+slot,after),
        Equal.cong(Array<Nat> & Nat,+List<Band.Upper>,pair => Upper.terms_with(~lift,base,1n+k,slot,pair,more),
          Array.get(Nat,View.build(Nat,tree),U32.from_nat(slot)),(View.build(Nat,tree),head),read_exact(tree,slot)),
        native_terms_exact(~lift,base,k,tree,1n+slot,after))

def add_index_pair(~lift: Nat -> Nat -> Digits.Number,+base: Nat,+tree: View.Tree<Nat>,+holes: Nat,+more: +List<Band.Upper>) -> +List<Band.Upper>:
  +even = Bucket.slot(holes,False{})
  +odd = Bucket.slot(holes,True{})
  Upper.include_term(~lift,base,Laws.at(tree,odd),odd,Upper.include_term(~lift,base,Laws.at(tree,even),even,more))

def pair_labels(~lift: Nat -> Nat -> Digits.Number,+base: Nat,+tree: View.Tree<Nat>,+holes: Nat,+more: +List<Band.Upper>) ->
  {add_index_pair(~lift,base,tree,holes,more) == Laws.pair(~lift,base,tree,holes,more) : +List<Band.Upper>}:
  +even = Bucket.slot(holes,False{})
  +odd = Bucket.slot(holes,True{})
  +head = Laws.at(tree,even)
  +tail = Laws.at(tree,odd)
  +previous = Upper.include_term(~lift,base,head,even,more)
  +labeled = Laws.add_label(~lift,base,holes,False{},head,more)
  Equal.trans(+List<Band.Upper>,add_index_pair(~lift,base,tree,holes,more),Upper.include_term(~lift,base,tail,odd,labeled),Laws.pair(~lift,base,tree,holes,more),
    Equal.cong(+List<Band.Upper>,+List<Band.Upper>,rest => Upper.include_term(~lift,base,tail,odd,rest),previous,labeled,include_at(~lift,base,holes,False{},head,more)),
    include_at(~lift,base,holes,True{},tail,labeled))

def pairs_exact(~lift: Nat -> Nat -> Digits.Number,+base: Nat,+left: Nat,+tree: View.Tree<Nat>,+holes: Nat,+more: +List<Band.Upper>) ->
  {raw_terms(~lift,base,1n+Nat.mul(left,2n),tree,Bucket.slot(holes,False{}),more) ==
    Laws.paired_terms(~lift,base,1n+left,tree,holes,more) : +List<Band.Upper>}:
  match left:
    case 0n: pair_labels(~lift,base,tree,holes,more)
    case 1n++k:
      +before = add_index_pair(~lift,base,tree,holes,more)
      +after = Laws.pair(~lift,base,tree,holes,more)
      Equal.trans(+List<Band.Upper>,raw_terms(~lift,base,1n+Nat.mul(k,2n),tree,Bucket.slot(1n+holes,False{}),before),
        raw_terms(~lift,base,1n+Nat.mul(k,2n),tree,Bucket.slot(1n+holes,False{}),after),Laws.paired_terms(~lift,base,1n+k,tree,1n+holes,after),
        Equal.cong(+List<Band.Upper>,+List<Band.Upper>,n => raw_terms(~lift,base,1n+Nat.mul(k,2n),tree,Bucket.slot(1n+holes,False{}),n),before,after,
          pair_labels(~lift,base,tree,holes,more)),
        pairs_exact(~lift,base,k,tree,1n+holes,after))

def Laws.codec_roof_reference_terms_exact(lift,base,tree,cap):
  +source = Nat.sub(Upper.spectrum_slots(cap),1n)
  +bound = Terms.max_holes(cap)
  +count : Nat = 1n+Nat.mul(bound,2n)
  Equal.trans(+List<Band.Upper>,Upper.terms_with(~lift,base,source,0n,Array.get(Nat,View.build(Nat,tree),0),[]),
    Upper.terms_with(~lift,base,count,0n,Array.get(Nat,View.build(Nat,tree),0),[]),Laws.paired_terms(~lift,base,1n+bound,tree,0n,[]),
    Equal.cong(Nat,+List<Band.Upper>,n => Upper.terms_with(~lift,base,n,0n,Array.get(Nat,View.build(Nat,tree),0),[]),source,count,Native.count_exact(cap)),
    Equal.trans(+List<Band.Upper>,Upper.terms_with(~lift,base,count,0n,Array.get(Nat,View.build(Nat,tree),0),[]),raw_terms(~lift,base,count,tree,0n,[]),
      Laws.paired_terms(~lift,base,1n+bound,tree,0n,[]),native_terms_exact(~lift,base,count,tree,0n,[]),pairs_exact(~lift,base,bound,tree,0n,[])))

def represented(~lift: Nat -> Nat -> Digits.Number,+base: Nat,-table: Array<Nat>,+cap: Nat,
  snapshot: View.Snapshot(Nat,table)) -> Laws.ReferenceView(~lift,base,table,cap):
  (+tree,+same) = snapshot
  -copy = View.build(Nat,tree)
  +count = Nat.sub(Upper.spectrum_slots(cap),1n)
  (tree,(same,
    Equal.trans(+List<Band.Upper>,Upper.terms_with(~lift,base,count,0n,Array.get(Nat,table,0),[]),
      Upper.terms_with(~lift,base,count,0n,Array.get(Nat,copy,0),[]),Laws.paired_terms(~lift,base,1n+Terms.max_holes(cap),tree,0n,[]),
      Equal.cong(Array<Nat>,+List<Band.Upper>,a => Upper.terms_with(~lift,base,count,0n,Array.get(Nat,a,0),[]),table,copy,
        Equal.sym(Array<Nat>,copy,table,same)),
      Laws.codec_roof_reference_terms_exact(~lift,base,tree,cap))))

def Laws.codec_roof_reference_view(lift,base,table,cap):
  represented(~lift,base,table,cap,View.snapshot(Nat,table))
