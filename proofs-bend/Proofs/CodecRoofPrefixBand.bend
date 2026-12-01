import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecArrayUpdate.bend as View
import ./CodecRoofBandPairsLaws.bend as BandPairs
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofNativePrefix.bend as Prefix
import ./CodecRoofReferenceMerge.bend as WeightedProof
import ./CodecRoofReferenceMergeLaws.bend as Weighted
import ./CodecRoofReferenceSumLaws.bend as RefSum
import ./CodecRoofReferenceTerms.bend as TermsProof
import ./CodecRoofSpectrumShape.bend as ShapeProof
import ./CodecRoofSpectrumShapeLaws.bend as Shape
import ./CodecRoofTermSelectLaws.bend as Sparse
import ./CodecRoofSpanWrite.bend as Read
import ./CodecRoofTerms.bend as NativeTerms
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofPrefixBandLaws.bend as Laws

def read_matches(+tree: View.Tree<Nat>,+holes: Nat,+odd: Bool,-table: Array<Nat>,+wanted: Nat,
  same: {View.build(Nat,tree) == table : Array<Nat>},read: {Laws.read(U32.from_nat(Bucket.slot(holes,odd)),table) == wanted : Nat}) ->
  {RefSum.bin(tree,holes,odd) == wanted : Nat}:
  +slot = Bucket.slot(holes,odd)
  +observed = U32.from_nat(slot)
  -copy = View.build(Nat,tree)
  -actual = Laws.read(observed,copy)
  +expected = RefSum.bin(tree,holes,odd)
  Equal.trans(Nat,expected,actual,wanted,
    Equal.sym(Nat,actual,expected,Equal.cong(Array<Nat> & Nat,Nat,Read.value(Nat),Array.get(Nat,copy,observed),
      (copy,expected),TermsProof.read_exact(tree,slot))),
    Equal.trans(Nat,actual,Laws.read(observed,table),wanted,
      Equal.cong(Array<Nat>,Nat,Laws.read(observed),copy,table,same),read))

def transport_bin(~mass: Digits.Number -> Nat,+holes: Nat,+odd: Bool,+wanted: Nat,-actual: Merge.Spectrum,-paired: Merge.Spectrum,
  same: {actual == paired : Merge.Spectrum},count: Sparse.BinMass(~mass,holes,odd,wanted,actual)) ->
  Sparse.BinMass(~mass,holes,odd,wanted,paired):
  %same : Sparse.BinMass(~mass,holes,odd,wanted,_)
  count

def reserve(~mass: Digits.Number -> Nat,~prefix: +List<Bool>,~depth: Nat,~allowance: Nat,~cap: Nat,~fuel: Nat,
  ~native_bins: Laws.NativeBins(~mass,~prefix,~depth,~allowance,~cap,~fuel),
  ~reference_bins: Laws.ReferenceBins(~prefix,~cap),
  +native: View.Tree<Digits.Number>,+reference: View.Tree<Nat>,+remaining: Nat,+peak: Merge.Sizes,
  +same: {Prefix.spectrum(prefix,depth,allowance,cap,fuel) ==
    Merge.Closed{Terms.paired_terms(1n+Terms.max_holes(cap),native,0n,[]),remaining,peak} : Merge.Spectrum},
  +table: {View.build(Nat,reference) == Prefix.reference(prefix,cap) : Array<Nat>},
  +holes: Nat,+odd: Bool,+within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool}) ->
  {mass(Sparse.lookup(holes,odd,Terms.paired_terms(1n+Terms.max_holes(cap),native,0n,[]))) == RefSum.bin(reference,holes,odd) : Nat}:
  +wanted = Prefix.count(prefix,cap,holes,odd,Frontier.compile())
  +paired = Terms.paired_terms(1n+Terms.max_holes(cap),native,0n,[])
  +expected = RefSum.bin(reference,holes,odd)
  Equal.trans(Nat,mass(Sparse.lookup(holes,odd,paired)),wanted,expected,
    transport_bin(~mass,holes,odd,wanted,Prefix.spectrum(prefix,depth,allowance,cap,fuel),Merge.Closed{paired,remaining,peak},
      same,native_bins(holes,odd,within)),
    Equal.sym(Nat,expected,wanted,read_matches(reference,holes,odd,Prefix.reference(prefix,cap),wanted,table,reference_bins(holes,odd,within))))

def compare_views(~mass: Digits.Number -> Nat,~lift: Nat -> Digits.Number,
  ~exact: @+n: Nat -> {mass(lift(1n+n)) == 1n+n : Nat},
  ~deposit: @+pass: Bool -> @+a: Digits.Number -> @+b: Digits.Number ->
    {mass(Count.finish_one(pass,b,a)) == Nat.add(mass(a),Bool.pick(Nat,pass,mass(b),0n)) : Nat},
  ~combine: @+prior: Digits.Number -> @+upper: Digits.Number -> @+lower: Digits.Number ->
    {mass(Band.accumulate(prior,upper,lower)) == Nat.add(mass(prior),Nat.mul(mass(upper),mass(lower))) : Nat},
  ~prefix: +List<Bool>,~depth: Nat,~allowance: Nat,~cap: Nat,~fuel: Nat,
  ~native_bins: Laws.NativeBins(~mass,~prefix,~depth,~allowance,~cap,~fuel),~reference_bins: Laws.ReferenceBins(~prefix,~cap),
  +domain: Sum.Domain,+zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  +items: +List<Band.Upper>,+remaining: Nat,+peak: Merge.Sizes,
  closed: {Prefix.spectrum(prefix,depth,allowance,cap,fuel) == Merge.Closed{items,remaining,peak} : Merge.Spectrum},
  shape: Shape.Shape(cap,Merge.Closed{items,remaining,peak}),
  snapshot: View.Snapshot(Nat,Prefix.reference(prefix,cap))) ->
  Laws.Agrees(~mass,~lift,prefix,cap,domain,Merge.Closed{items,remaining,peak}):
  (+native,+same_items) = shape
  (+reference,+table) = snapshot
  +paired = Terms.paired_terms(1n+Terms.max_holes(cap),native,0n,[])
  +same = Equal.trans(Merge.Spectrum,Prefix.spectrum(prefix,depth,allowance,cap,fuel),
    Merge.Closed{items,remaining,peak},Merge.Closed{paired,remaining,peak},closed,
    Equal.cong(+List<Band.Upper>,Merge.Spectrum,t => Merge.Closed{t,remaining,peak},items,paired,same_items))
  +bins = Weighted.codec_roof_merge_bins_from_lookup(~mass,~native,~reference,~cap,
    ~(holes => odd => within => reserve(~mass,~prefix,~depth,~allowance,~cap,~fuel,~native_bins,~reference_bins,
      native,reference,remaining,peak,same,table,holes,odd,within)))
  +digit_items = Weighted.native_readout(View.build(Digits.Number,native),cap)
  +reference_items = RefSum.readout(~lift,View.build(Nat,reference),cap)
  -actual_items = RefSum.readout(~lift,Prefix.reference(prefix,cap),cap)
  +initial : Digits.Number = Digits.NumberZero{}
  Equal.trans(Nat,Weighted.tally(~mass,domain,items,initial),Weighted.tally(~mass,domain,digit_items,initial),
    Weighted.tally(~mass,domain,actual_items,initial),
    Equal.cong(+List<Band.Upper>,Nat,t => Weighted.tally(~mass,domain,t,initial),items,digit_items,
      Equal.trans(+List<Band.Upper>,items,paired,digit_items,same_items,
        Equal.sym(+List<Band.Upper>,digit_items,paired,NativeTerms.paired_length(native,cap)))),
    Equal.trans(Nat,Weighted.tally(~mass,domain,digit_items,initial),Weighted.tally(~mass,domain,reference_items,initial),
      Weighted.tally(~mass,domain,actual_items,initial),
      Weighted.codec_roof_reference_merge_sum_agrees(~mass,~lift,~exact,~deposit,~combine,native,reference,domain,cap,initial,zero,bins),
      Equal.cong(Array<Nat>,Nat,a => Weighted.tally(~mass,domain,RefSum.readout(~lift,a,cap),initial),
        View.build(Nat,reference),Prefix.reference(prefix,cap),table)))

def verify_spectrum(~mass: Digits.Number -> Nat,~lift: Nat -> Digits.Number,
  ~exact: @+n: Nat -> {mass(lift(1n+n)) == 1n+n : Nat},
  ~deposit: @+pass: Bool -> @+a: Digits.Number -> @+b: Digits.Number ->
    {mass(Count.finish_one(pass,b,a)) == Nat.add(mass(a),Bool.pick(Nat,pass,mass(b),0n)) : Nat},
  ~combine: @+prior: Digits.Number -> @+upper: Digits.Number -> @+lower: Digits.Number ->
    {mass(Band.accumulate(prior,upper,lower)) == Nat.add(mass(prior),Nat.mul(mass(upper),mass(lower))) : Nat},
  ~prefix: +List<Bool>,~depth: Nat,~allowance: Nat,~cap: Nat,~fuel: Nat,
  ~native_bins: Laws.NativeBins(~mass,~prefix,~depth,~allowance,~cap,~fuel),~reference_bins: Laws.ReferenceBins(~prefix,~cap),
  +domain: Sum.Domain,+zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  actual: Merge.Spectrum,
  same: {Prefix.spectrum(prefix,depth,allowance,cap,fuel) == actual : Merge.Spectrum},
  shape: Shape.Shape(cap,actual)) ->
  Laws.Agrees(~mass,~lift,prefix,cap,domain,actual):
  match actual:
    case Merge.Cutoff{_,_}: Unit{}
    case Merge.Closed{items,remaining,peak}:
      compare_views(~mass,~lift,~exact,~deposit,~combine,~prefix,~depth,~allowance,~cap,~fuel,~native_bins,~reference_bins,
        domain,zero,items,remaining,peak,same,shape,View.snapshot(Nat,Prefix.reference(prefix,cap)))

def Laws.codec_roof_completed_prefix_band_agrees(mass,lift,exact,deposit,combine,prefix,depth,allowance,cap,fuel,native_bins,reference_bins,domain,zero):
  verify_spectrum(~mass,~lift,~exact,~deposit,~combine,~prefix,~depth,~allowance,~cap,~fuel,~native_bins,~reference_bins,
    domain,zero,Prefix.spectrum(prefix,depth,allowance,cap,fuel),{==},
    Shape.codec_roof_scheduler_spectrum_shape(~Merge.scan_layer(~Weights.add,~Merge.key),~Merge.key,
      Upper.columns(Upper.masks(10n,prefix)),Merge.layout_limited(depth,allowance),cap,fuel,Frontier.compile()))

def receipt_value(~mass: Digits.Number -> Nat,~lift: Nat -> Digits.Number,+prefix: +List<Bool>,+cap: Nat,+domain: Sum.Domain,+fuel: Nat,
  +terms: +List<Band.Upper>,+remaining: Nat,+peak: Merge.Sizes,result: Band.Cache & Digits.Number,
  exact: {BandPairs.result_mass(~mass,result) ==
    Weighted.tally(~mass,domain,RefSum.readout(~lift,Prefix.reference(prefix,cap),cap),Digits.NumberZero{}) : Nat}) ->
  Laws.ReceiptAgrees(~mass,~lift,prefix,cap,domain,fuel,Merge.Closed{terms,remaining,peak},Merge.finish_count(result,Nat.sub(fuel,remaining),peak)):
  (_,amount) = result
  (exact,({==},{==}))

def Laws.codec_roof_prefix_band_receipt_agrees(mass,lift,prefix,cap,domain,fuel,spectrum,counts):
  match spectrum:
    case Merge.Cutoff{remaining,peak}: ({==},{==})
    case Merge.Closed{+terms,+remaining,+peak}:
      receipt_value(~mass,~lift,prefix,cap,domain,fuel,terms,remaining,peak,
        Band.sum(terms,Sum.cache(domain),Digits.NumberZero{}),counts)
