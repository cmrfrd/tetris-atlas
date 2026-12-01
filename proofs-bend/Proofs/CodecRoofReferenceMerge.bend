import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ./Arithmetic.bend as A
import ./CodecArrayUpdate.bend as View
import ./CodecRoofBandPairs.bend as PairsProof
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofReferenceSum.bend as RefProof
import ./CodecRoofReferenceSumLaws.bend as Reference
import ./CodecRoofReferenceTermsLaws.bend as RefTerms
import ./CodecRoofTermSelect.bend as SelectProof
import ./CodecRoofTermSelectLaws.bend as Sparse
import ./CodecRoofTerms.bend as NativeProof
import ./CodecRoofTermsLaws.bend as Native
import ./CodecRoofReferenceMergeLaws.bend as Laws

def align_label(~mass: Digits.Number -> Nat,+domain: Sum.Domain,+holes: Nat,+odd: Bool,+amount: Digits.Number,+wanted: Nat,
  +rest: +List<Band.Upper>,+target: Nat,+zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  exact: {mass(amount) == wanted : Nat},same_rest: {Sum.total(~mass,domain,rest) == target : Nat}) ->
  {Sum.total(~mass,domain,Native.add_label(holes,odd,amount,rest)) ==
    Reference.contribution(~mass,domain,holes,odd,wanted,target) : Nat}:
  +prior = Sum.total(~mass,domain,rest)
  +after = Reference.contribution(~mass,domain,holes,odd,mass(amount),prior)
  +aligned = Reference.contribution(~mass,domain,holes,odd,wanted,prior)
  +expected = Reference.contribution(~mass,domain,holes,odd,wanted,target)
  Equal.trans(Nat,Sum.total(~mass,domain,Native.add_label(holes,odd,amount,rest)),after,expected,
    PairsProof.add_label(~mass,domain,holes,odd,amount,rest,zero),
    Equal.trans(Nat,after,aligned,expected,
      Equal.cong(Nat,Nat,n => Reference.contribution(~mass,domain,holes,odd,n,prior),mass(amount),wanted,exact),
      Equal.cong(Nat,Nat,n => Reference.contribution(~mass,domain,holes,odd,wanted,n),prior,target,same_rest)))

def verified(~mass: Digits.Number -> Nat,+domain: Sum.Domain,+native: View.Tree<Digits.Number>,+reference: View.Tree<Nat>,
  count: Nat,+holes: Nat,+rest: +List<Band.Upper>,+target: Nat,+zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  same: Laws.SameBins(~mass,native,reference,count,holes),same_rest: {Sum.total(~mass,domain,rest) == target : Nat}) ->
  {Sum.total(~mass,domain,Native.paired_terms(count,native,holes,rest)) ==
    Reference.score(~mass,domain,reference,count,holes,target) : Nat}:
  match count:
    case 0n: same_rest
    case 1n+k:
      (even,(odd,tail)) = same
      +native_even = Laws.bin(native,holes,False{})
      +reference_even = Reference.bin(reference,holes,False{})
      +reference_odd = Reference.bin(reference,holes,True{})
      +partial = Native.add_label(holes,False{},native_even,rest)
      +subtotal = Reference.contribution(~mass,domain,holes,False{},reference_even,target)
      verified(~mass,domain,native,reference,k,1n+holes,Native.add_bucket_pair(native,holes,rest),
        Reference.contribution(~mass,domain,holes,True{},reference_odd,subtotal),zero,tail,
        align_label(~mass,domain,holes,True{},Laws.bin(native,holes,True{}),reference_odd,partial,subtotal,zero,odd,
          align_label(~mass,domain,holes,False{},native_even,reference_even,rest,target,zero,even,same_rest)))

def Laws.codec_roof_merge_terms_total(mass,domain,native,reference,count,holes,rest,zero,same):
  verified(~mass,domain,native,reference,count,holes,rest,Sum.total(~mass,domain,rest),zero,same,{==})

def read_bin(~mass: Digits.Number -> Nat,~native: View.Tree<Digits.Number>,~reference: View.Tree<Nat>,~cap: Nat,
  ~known: Laws.BinLookups(~mass,~native,~reference,~cap),+holes: Nat,+odd: Bool,
  +within: {Nat.is_le(holes,Native.max_holes(cap)) == True{} : Bool}) ->
  {mass(Laws.bin(native,holes,odd)) == Reference.bin(reference,holes,odd) : Nat}:
  +items = Native.paired_terms(1n+Native.max_holes(cap),native,0n,[])
  +read = Sparse.lookup(holes,odd,items)
  +amount = Laws.bin(native,holes,odd)
  Equal.trans(Nat,mass(amount),mass(read),Reference.bin(reference,holes,odd),
    Equal.cong(Digits.Number,Nat,mass,amount,read,
      Equal.sym(Digits.Number,read,amount,SelectProof.find_label(native,cap,holes,odd,within))),
    known(holes,odd,within))

def bounded_bins(~mass: Digits.Number -> Nat,~native: View.Tree<Digits.Number>,~reference: View.Tree<Nat>,~cap: Nat,
  ~known: Laws.BinLookups(~mass,~native,~reference,~cap),
  count: Nat,+holes: Nat,+bound: {Nat.is_le(Nat.add(count,holes),1n+Native.max_holes(cap)) == True{} : Bool}) ->
  Laws.SameBins(~mass,native,reference,count,holes):
  match count:
    case 0n: Unit{}
    case 1n++k:
      +top = Native.max_holes(cap)
      +within = A.le_trans(holes,Nat.add(k,holes),top,A.add_right(0n,k,holes,A.zero_le(k)),bound)
      +next = A.le_left(1n+Nat.add(k,holes),Nat.add(k,1n+holes),1n+top,
        Equal.sym(Nat,Nat.add(k,1n+holes),1n+Nat.add(k,holes),A.add_succ(k,holes)),bound)
      (read_bin(~mass,~native,~reference,~cap,~known,holes,False{},within),
        (read_bin(~mass,~native,~reference,~cap,~known,holes,True{},within),
          bounded_bins(~mass,~native,~reference,~cap,~known,k,1n+holes,next)))

def Laws.codec_roof_merge_bins_from_lookup(mass,native,reference,cap,known):
  +top : Nat = 1n+Native.max_holes(cap)
  +range = A.le_left(top,Nat.add(top,0n),top,
    Equal.sym(Nat,Nat.add(top,0n),top,A.add_zero(top)),A.le_refl(top))
  bounded_bins(~mass,~native,~reference,~cap,~known,top,0n,range)

def Laws.codec_roof_reference_merge_sum_agrees(mass,lift,exact,deposit,combine,native,reference,domain,cap,initial,zero,same):
  +count : Nat = 1n+Native.max_holes(cap)
  +native_items = Laws.native_readout(View.build(Digits.Number,native),cap)
  +reference_items = Reference.readout(~lift,View.build(Nat,reference),cap)
  +native_pairs = Native.paired_terms(count,native,0n,[])
  +reference_pairs = RefTerms.paired_terms(~(_ => lift),0n,count,reference,0n,[])
  +score = Reference.score(~mass,domain,reference,count,0n,0n)
  +wanted = Nat.add(mass(initial),score)
  +native_total = Sum.total(~mass,domain,native_pairs)
  +reference_total = Sum.total(~mass,domain,reference_pairs)
  +native_known = PairsProof.observed(~mass,Sum.cache(domain),Band.sum(native_pairs,Sum.cache(domain),initial),Nat.add(mass(initial),native_total),
    Sum.codec_roof_band_sum_exact(~mass,~deposit,~combine,domain,native_pairs,initial,zero))
  +reference_known = PairsProof.observed(~mass,Sum.cache(domain),Band.sum(reference_pairs,Sum.cache(domain),initial),Nat.add(mass(initial),reference_total),
    Sum.codec_roof_band_sum_exact(~mass,~deposit,~combine,domain,reference_pairs,initial,zero))
  +actual = Laws.tally(~mass,domain,native_items,initial)
  +expected = Laws.tally(~mass,domain,reference_items,initial)
  +score_native = Equal.trans(Nat,Laws.tally(~mass,domain,native_pairs,initial),Nat.add(mass(initial),native_total),wanted,native_known,
    Equal.cong(Nat,Nat,n => Nat.add(mass(initial),n),native_total,score,
      Laws.codec_roof_merge_terms_total(~mass,domain,native,reference,count,0n,[],zero,same)))
  +score_reference = Equal.trans(Nat,Laws.tally(~mass,domain,reference_pairs,initial),Nat.add(mass(initial),reference_total),wanted,reference_known,
    Equal.cong(Nat,Nat,n => Nat.add(mass(initial),n),reference_total,score,
      Reference.codec_roof_reference_terms_total(~mass,~lift,~exact,domain,reference,count,0n,[])))
  +by_native = Equal.trans(Nat,actual,Laws.tally(~mass,domain,native_pairs,initial),wanted,
    Equal.cong(+List<Band.Upper>,Nat,items => Laws.tally(~mass,domain,items,initial),
      native_items,native_pairs,NativeProof.paired_length(native,cap)),score_native)
  +by_reference = Equal.trans(Nat,expected,Laws.tally(~mass,domain,reference_pairs,initial),wanted,
    Equal.cong(+List<Band.Upper>,Nat,items => Laws.tally(~mass,domain,items,initial),
      reference_items,reference_pairs,RefTerms.codec_roof_reference_terms_exact(~(_ => lift),0n,reference,cap)),score_reference)
  Equal.trans(Nat,actual,wanted,expected,by_native,Equal.sym(Nat,expected,wanted,by_reference))
