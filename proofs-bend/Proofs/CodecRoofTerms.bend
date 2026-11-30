import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofMerge.bend as Merge
import ./Arithmetic.bend as A
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecArrayUpdate.bend as U
import ./CodecFactorOrder.bend as Order
import ../Tetris/CodecPacked.bend as Pack
import ./CodecArrayAddress.bend as AP
import ./CodecArrayAddressLaws.bend as Addr
import ./CodecRoofEmitBounds.bend as Bounds
import ./CodecRoofEmitBoundsLaws.bend as Layout
import ./Equality.bend as Eq
import ./Bits.bend as Bits
import ./CodecArrayUpdateLaws.bend as Update


import ./CodecRoofEmitLaws.bend as Emit
import ./CodecRoofTermsLaws.bend as Laws

def divide_bucket(+holes: Nat,+odd: Bool,+prior: Nat) ->
  {Nat.divmod.go(Emit.slot(holes,odd),1n,prior,0n) == (Nat.add(prior,holes),Laws.parity(odd)) : Nat & Nat}:
  match holes odd:
    case 0n False{}: Equal.cong(Nat,Nat & Nat,q => (q,0n),prior,Nat.add(prior,0n),Equal.sym(Nat,Nat.add(prior,0n),prior,A.add_zero(prior)))
    case 0n True{}: Equal.cong(Nat,Nat & Nat,q => (q,1n),prior,Nat.add(prior,0n),Equal.sym(Nat,Nat.add(prior,0n),prior,A.add_zero(prior)))
    case 1n++k False{}:
      Equal.trans(Nat & Nat,Nat.divmod.go(Emit.slot(k,False{}),1n,1n+prior,0n),(1n+Nat.add(prior,k),0n),(Nat.add(prior,1n+k),0n),
        divide_bucket(k,False{},1n+prior),Equal.cong(Nat,Nat & Nat,q => (q,0n),1n+Nat.add(prior,k),Nat.add(prior,1n+k),
          Equal.sym(Nat,Nat.add(prior,1n+k),1n+Nat.add(prior,k),A.add_succ(prior,k))))
    case 1n++k True{}:
      Equal.trans(Nat & Nat,Nat.divmod.go(Emit.slot(k,True{}),1n,1n+prior,0n),(1n+Nat.add(prior,k),1n),(Nat.add(prior,1n+k),1n),
        divide_bucket(k,True{},1n+prior),Equal.cong(Nat,Nat & Nat,q => (q,1n),1n+Nat.add(prior,k),Nat.add(prior,1n+k),
          Equal.sym(Nat,Nat.add(prior,1n+k),1n+Nat.add(prior,k),A.add_succ(prior,k))))

def divmod_bucket(+holes: Nat,+odd: Bool) ->
  {Nat.divmod(Emit.slot(holes,odd),2n) == (holes,Laws.parity(odd)) : Nat & Nat}:
  divide_bucket(holes,odd,0n)

def labels(+amount: Digits.Number,+more: +List<Band.Upper>, pair: Nat & Nat) -> +List<Band.Upper>:
  (holes,odd) = pair
  Con{Band.Upper{holes,odd,amount},more}

def labels_projected(+amount: Digits.Number,+more: +List<Band.Upper>,pair: Nat & Nat) ->
  {Con{Band.Upper{Nat.div.go(pair),Nat.mod.go(pair),amount},more} == labels(amount,more,pair) : +List<Band.Upper>}:
  (holes,odd) = pair
  {==}

def include_at(+holes: Nat,+odd: Bool,amount: Digits.Number,+more: +List<Band.Upper>) ->
  {Merge.include(amount,Emit.slot(holes,odd),more) ==
    Bool.pick(+List<Band.Upper>,Digits.is_zero(amount),more,Con{Band.Upper{holes,Laws.parity(odd),amount},more}) : +List<Band.Upper>}:
  match amount:
    case Digits.NumberZero{}: {==}
    case Digits.NumberDigit{+low,+high}:
      +index = Emit.slot(holes,odd)
      +value : Digits.Number = Digits.NumberDigit{low,high}
      -pair = Nat.divmod(index,2n)
      Equal.trans(+List<Band.Upper>,Merge.include(value,index,more),labels(value,more,pair),Con{Band.Upper{holes,Laws.parity(odd),value},more},
        labels_projected(value,more,Nat.divmod(index,2n)),
        Equal.cong(Nat & Nat,+List<Band.Upper>,labels(value,more),pair,(holes,Laws.parity(odd)),divmod_bucket(holes,odd)))

def observe(+tree: U.Tree<Digits.Number>,+index: Nat) ->
  U.ReadAt(Digits.Number,U.build(Digits.Number,tree),Update.extent(Digits.Number,U.build(Digits.Number,tree)),U32.from_nat(index)):
  U.native_read_at_known_size(Digits.Number,U.build(Digits.Number,tree),Update.extent(Digits.Number,U.build(Digits.Number,tree)),
    U32.from_nat(index),U.size_matches(Digits.Number,U.build(Digits.Number,tree)))


def observed(+tree: U.Tree<Digits.Number>,+index: Nat,
  witness: U.ReadAt(Digits.Number,U.build(Digits.Number,tree),Update.extent(Digits.Number,U.build(Digits.Number,tree)),U32.from_nat(index))) ->
  {Array.get(Digits.Number,U.build(Digits.Number,tree),U32.from_nat(index)) == (U.build(Digits.Number,tree),Laws.at(tree,index)) : Array<Digits.Number> & Digits.Number}:
  (+value,(read,exact)) = witness
  -table = U.build(Digits.Number,tree)
  Equal.trans(Array<Digits.Number> & Digits.Number,Array.get(Digits.Number,table,U32.from_nat(index)),(table,value),(table,Laws.at(tree,index)),
    read,Equal.cong(Digits.Number,Array<Digits.Number> & Digits.Number,v => (table,v),value,Laws.at(tree,index),Equal.sym(Digits.Number,Laws.at(tree,index),value,exact)))

def raw_terms(left: Nat,+tree: U.Tree<Digits.Number>,+index: Nat,+more: +List<Band.Upper>) -> +List<Band.Upper>:
  match left:
    case 0n: Merge.include(Laws.at(tree,index),index,more)
    case 1n++k: raw_terms(k,tree,1n+index,Merge.include(Laws.at(tree,index),index,more))

def native_terms_exact(left: Nat,+tree: U.Tree<Digits.Number>,+index: Nat,+more: +List<Band.Upper>) ->
  {Merge.terms(left,index,Array.get(Digits.Number,U.build(Digits.Number,tree),U32.from_nat(index)),more) ==
    raw_terms(left,tree,index,more) : +List<Band.Upper>}:
  match left:
    case 0n:
      Equal.cong(Array<Digits.Number> & Digits.Number,+List<Band.Upper>,pair => Merge.terms(0n,index,pair,more),
        Array.get(Digits.Number,U.build(Digits.Number,tree),U32.from_nat(index)),(U.build(Digits.Number,tree),Laws.at(tree,index)),
        observed(tree,index,observe(tree,index)))
    case 1n++k:
      +head = Laws.at(tree,index)
      +after = Merge.include(head,index,more)
      Equal.trans(+List<Band.Upper>,Merge.terms(1n+k,index,Array.get(Digits.Number,U.build(Digits.Number,tree),U32.from_nat(index)),more),
        Merge.terms(1n+k,index,(U.build(Digits.Number,tree),head),more),raw_terms(k,tree,1n+index,after),
        Equal.cong(Array<Digits.Number> & Digits.Number,+List<Band.Upper>,pair => Merge.terms(1n+k,index,pair,more),
          Array.get(Digits.Number,U.build(Digits.Number,tree),U32.from_nat(index)),(U.build(Digits.Number,tree),head),observed(tree,index,observe(tree,index))),
        native_terms_exact(k,tree,1n+index,after))

def add_index_pair(+tree: U.Tree<Digits.Number>,+holes: Nat,+more: +List<Band.Upper>) -> +List<Band.Upper>:
  +even = Emit.slot(holes,False{})
  +odd = Emit.slot(holes,True{})
  Merge.include(Laws.at(tree,odd),odd,Merge.include(Laws.at(tree,even),even,more))

def pair_labels(+tree: U.Tree<Digits.Number>,+holes: Nat,+more: +List<Band.Upper>) ->
  {add_index_pair(tree,holes,more) == Laws.add_bucket_pair(tree,holes,more) : +List<Band.Upper>}:
  +even = Emit.slot(holes,False{})
  +odd = Emit.slot(holes,True{})
  +head = Laws.at(tree,even)
  +tail = Laws.at(tree,odd)
  +previous = Merge.include(head,even,more)
  +labeled = Laws.add_label(holes,False{},head,more)
  Equal.trans(+List<Band.Upper>,Merge.include(tail,odd,previous),Merge.include(tail,odd,labeled),Laws.add_bucket_pair(tree,holes,more),
    Equal.cong(+List<Band.Upper>,+List<Band.Upper>,rest => Merge.include(tail,odd,rest),previous,labeled,include_at(holes,False{},head,more)),
    include_at(holes,True{},tail,labeled))

def pairs_exact(+left: Nat,+tree: U.Tree<Digits.Number>,+holes: Nat,+more: +List<Band.Upper>) ->
  {raw_terms(1n+Nat.mul(left,2n),tree,Emit.slot(holes,False{}),more) ==
    Laws.paired_terms(1n+left,tree,holes,more) : +List<Band.Upper>}:
  match left:
    case 0n: pair_labels(tree,holes,more)
    case 1n++k:
      +before = add_index_pair(tree,holes,more)
      +after = Laws.add_bucket_pair(tree,holes,more)
      Equal.trans(+List<Band.Upper>,raw_terms(1n+Nat.mul(k,2n),tree,Emit.slot(1n+holes,False{}),before),
        raw_terms(1n+Nat.mul(k,2n),tree,Emit.slot(1n+holes,False{}),after),Laws.paired_terms(1n+k,tree,1n+holes,after),
        Equal.cong(+List<Band.Upper>,+List<Band.Upper>,n => raw_terms(1n+Nat.mul(k,2n),tree,Emit.slot(1n+holes,False{}),n),before,after,
          pair_labels(tree,holes,more)),
        pairs_exact(k,tree,1n+holes,after))

def count_exact(+cap: Nat) ->
  {Nat.sub(Upper.spectrum_slots(cap),1n) == 1n+Nat.mul(Laws.max_holes(cap),2n) : Nat}:
  +bound = Laws.max_holes(cap)
  +size = Nat.mul(1n+bound,2n)
  +tail = Nat.mul(bound,2n)
  Equal.trans(Nat,Nat.sub(Upper.spectrum_slots(cap),1n),Nat.sub(size,1n),1n+tail,
    Equal.cong(Nat,Nat,n => Nat.sub(n,1n),Upper.spectrum_slots(cap),size,Order.mul_comm(2n,1n+bound)),
    A.sub_zero(1n+tail))

def paired_length(+tree: U.Tree<Digits.Number>,+cap: Nat) ->
  {Merge.terms(Nat.sub(Upper.spectrum_slots(cap),1n),0n,Array.get(Digits.Number,U.build(Digits.Number,tree),0),[]) ==
    Laws.paired_terms(1n+Laws.max_holes(cap),tree,0n,[]) : +List<Band.Upper>}:
  +source = Nat.sub(Upper.spectrum_slots(cap),1n)
  +count : Nat = 1n+Nat.mul(Laws.max_holes(cap),2n)
  +bound = Laws.max_holes(cap)
  -table = U.build(Digits.Number,tree)
  Equal.trans(+List<Band.Upper>,Merge.terms(source,0n,Array.get(Digits.Number,table,0),[]),
    Merge.terms(count,0n,Array.get(Digits.Number,table,0),[]),Laws.paired_terms(1n+bound,tree,0n,[]),
    Equal.cong(Nat,+List<Band.Upper>,n => Merge.terms(n,0n,Array.get(Digits.Number,table,0),[]),source,count,count_exact(cap)),
    Equal.trans(+List<Band.Upper>,Merge.terms(count,0n,Array.get(Digits.Number,table,0),[]),raw_terms(count,tree,0n,[]),
      Laws.paired_terms(1n+bound,tree,0n,[]),native_terms_exact(count,tree,0n,[]),pairs_exact(bound,tree,0n,[])))

def represented(-table: Array<Digits.Number>,+cap: Nat,+remaining: Nat,+peak: Merge.Sizes,
  snapshot: U.Snapshot(Digits.Number,table)) -> Laws.FinishView(table,cap,remaining,peak):
  (+view,+same) = snapshot
  -copy = U.build(Digits.Number,view)
  +terms = Laws.paired_terms(1n+Laws.max_holes(cap),view,0n,[])
  +left = Nat.sub(Upper.spectrum_slots(cap),1n)
  (view,(same,
    Equal.trans(Merge.Spectrum,Merge.finish(Merge.Running{remaining,Merge.Last{table}},cap,peak),
      Merge.finish(Merge.Running{remaining,Merge.Last{copy}},cap,peak),Merge.Closed{terms,remaining,peak},
      Equal.cong(Array<Digits.Number>,Merge.Spectrum,a => Merge.finish(Merge.Running{remaining,Merge.Last{a}},cap,peak),table,copy,
        Equal.sym(Array<Digits.Number>,copy,table,same)),
      Equal.cong(+List<Band.Upper>,Merge.Spectrum,items => Merge.Closed{items,remaining,peak},
        Merge.terms(left,0n,Array.get(Digits.Number,copy,0),[]),terms,paired_length(view,cap)))))

def Laws.codec_roof_finish_pairs_exact(table,cap,remaining,peak):
  represented(table,cap,remaining,peak,U.snapshot(Digits.Number,table))

def slot_fits(+cap: Nat,+holes: Nat,odd: Bool,
  paired: {Nat.is_le(2n+Nat.mul(holes,2n),Bits.word_range(Laws.depth(cap))) == True{} : Bool}) ->
  {Nat.is_le(1n+Emit.slot(holes,odd),Bits.word_range(Laws.depth(cap))) == True{} : Bool}:
  match odd:
    case True{}: paired
    case False{}:
      +even : Nat = 1n+Nat.mul(holes,2n)
      A.le_trans(even,1n+even,Bits.word_range(Laws.depth(cap)),A.le_step(even,even,A.le_refl(even)),paired)

def depth_supported(+cap: Nat) -> {Nat.is_le(Laws.depth(cap),31n) == True{} : Bool}:
  +initial = Nat.is_le(Laws.depth(cap),8n)
  +room = Nat.is_le(Upper.spectrum_slots(cap),Bits.word_range(Laws.depth(cap)))
  A.le_trans(Laws.depth(cap),8n,31n,Eq.and_left(initial,room,Layout.codec_roof_histogram_allocation(cap)),{==})

def Laws.codec_roof_terminal_index_exact(cap,holes,odd,geometric,capped):
  +d = Laws.depth(cap)
  +index = Emit.slot(holes,odd)
  +raw = U32.from_nat(index)
  +fit = slot_fits(cap,holes,odd,Bounds.shifted_bin_fits(holes,cap,geometric,capped))
  +support = depth_supported(cap)
  +room = AP.range_monotone(d,32n,A.le_step(d,31n,support))
  +preserves = Bits.u32_from_nat_exact(index,A.le_trans(1n+index,Bits.word_range(d),Bits.word_range(32n),fit,room))
  +inside = Equal.trans(Bool,Nat.is_lt(U32.to_nat(raw),Bits.word_range(d)),Nat.is_lt(index,Bits.word_range(d)),True{},
    Equal.cong(Nat,Bool,n => Nat.is_lt(n,Bits.word_range(d)),U32.to_nat(raw),index,preserves),
    AP.successor_le_lt(index,Bits.word_range(d),fit))
  (preserves,Equal.trans(Nat,Addr.native_route(d,raw),U32.to_nat(raw),index,
    Addr.codec_array_position_exact(d,raw,support,inside),preserves))
