import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecArrayUpdate.bend as View
import ./CodecArrayUpdateLaws.bend as ArrayModel
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofTermsLaws.bend as Terms

# 181. Ordered readout of the reference histogram

def at(+tree: View.Tree<Nat>,+index: Nat) -> Nat:
  View.viewed(Nat,View.build(Nat,tree),ArrayModel.extent(Nat,View.build(Nat,tree)),U32.from_nat(index))

def add_label(~lift: Nat -> Nat -> Digits.Number,+base: Nat,+holes: Nat,+odd: Bool,amount: Nat,more: +List<Band.Upper>) -> +List<Band.Upper>:
  match amount:
    case 0n: more
    case 1n+k: Con{Band.Upper{holes,Terms.parity(odd),lift(base,1n+k)},more}

def pair(~lift: Nat -> Nat -> Digits.Number,+base: Nat,+tree: View.Tree<Nat>,+holes: Nat,+more: +List<Band.Upper>) -> +List<Band.Upper>:
  add_label(~lift,base,holes,True{},at(tree,Bucket.slot(holes,True{})),
    add_label(~lift,base,holes,False{},at(tree,Bucket.slot(holes,False{})),more))

def paired_terms(~lift: Nat -> Nat -> Digits.Number,+base: Nat,count: Nat,+tree: View.Tree<Nat>,+holes: Nat,+more: +List<Band.Upper>) -> +List<Band.Upper>:
  match count:
    case 0n: more
    case 1n+k: paired_terms(~lift,base,k,tree,1n+holes,pair(~lift,base,tree,holes,more))

# Guarantees: the reference readout emits precisely the positive counts for the reserved even/odd pairs in reverse slot order.
# Why it matters: the reference histogram's exact label counts can be used in the lower-band fold with the correct holes and parity.
law codec_roof_reference_terms_exact:
  for ~lift: Nat -> Nat -> Digits.Number
  for +base: Nat
  for +tree: View.Tree<Nat>
  for +cap: Nat
  {Upper.terms_with(~lift,base,Nat.sub(Upper.spectrum_slots(cap),1n),0n,Array.get(Nat,View.build(Nat,tree),0),[]) ==
    paired_terms(~lift,base,1n+Terms.max_holes(cap),tree,0n,[]) : +List<Band.Upper>}

def ReferenceView(~lift: Nat -> Nat -> Digits.Number,+base: Nat,-table: Array<Nat>,+cap: Nat) -> Type:
  Sigma<&1,&1,View.Tree<Nat>,tree =>
    {View.build(Nat,tree) == table : Array<Nat>} &
    {Upper.terms_with(~lift,base,Nat.sub(Upper.spectrum_slots(cap),1n),0n,Array.get(Nat,table,0),[]) ==
      paired_terms(~lift,base,1n+Terms.max_holes(cap),tree,0n,[]) : +List<Band.Upper>}>

# Guarantees: the paired readout applies to any native histogram through an exact array snapshot.
# Why it matters: the array stays affine in the reference counter while the proof can refer repeatedly to its labelled counts.
law codec_roof_reference_view:
  for ~lift: Nat -> Nat -> Digits.Number
  for +base: Nat
  for table: Array<Nat>
  for +cap: Nat
  ReferenceView(~lift,base,table,cap)
