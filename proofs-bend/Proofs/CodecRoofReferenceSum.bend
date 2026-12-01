import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecArrayUpdate.bend as View
import ./CodecRoofBandSum.bend as SumProof
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofReferenceTerms.bend as TermsProof
import ./CodecRoofReferenceTermsLaws.bend as Terms
import ./CodecRoofTermsLaws.bend as Native
import ./CodecRoofReferenceSumLaws.bend as Laws

def add_label(~mass: Digits.Number -> Nat,~lift: Nat -> Digits.Number,
  ~exact: @+n: Nat -> {mass(lift(1n+n)) == 1n+n : Nat},
  +domain: Sum.Domain,+holes: Nat,+odd: Bool,amount: Nat,+rest: +List<Band.Upper>,+target: Nat,
  same_rest: {Sum.total(~mass,domain,rest) == target : Nat}) ->
  {Sum.total(~mass,domain,Terms.add_label(~lift,holes,odd,amount,rest)) ==
    Laws.contribution(~mass,domain,holes,odd,amount,target) : Nat}:
  match amount:
    case 0n: same_rest
    case 1n++k:
      +weight = Sum.lower(~mass,domain,holes,Native.parity(odd))
      +prior = Sum.total(~mass,domain,rest)
      +original = Nat.add(Nat.mul(mass(lift(1n+k)),weight),prior)
      +updated = Nat.add(Nat.mul(1n+k,weight),prior)
      +wanted = Laws.contribution(~mass,domain,holes,odd,1n+k,target)
      Equal.trans(Nat,original,updated,wanted,
        Equal.cong(Nat,Nat,n => Nat.add(Nat.mul(n,weight),prior),mass(lift(1n+k)),1n+k,exact(k)),
        Equal.cong(Nat,Nat,n => Nat.add(Nat.mul(1n+k,weight),n),prior,target,same_rest))

def verified(~mass: Digits.Number -> Nat,~lift: Nat -> Digits.Number,
  ~exact: @+n: Nat -> {mass(lift(1n+n)) == 1n+n : Nat},
  +domain: Sum.Domain,+tree: View.Tree<Nat>,count: Nat,+holes: Nat,+rest: +List<Band.Upper>,+target: Nat,
  same_rest: {Sum.total(~mass,domain,rest) == target : Nat}) ->
  {Sum.total(~mass,domain,Terms.paired_terms(~lift,count,tree,holes,rest)) ==
    Laws.score(~mass,domain,tree,count,holes,target) : Nat}:
  match count:
    case 0n: same_rest
    case 1n+k:
      +even = Laws.bin(tree,holes,False{})
      +odd = Laws.bin(tree,holes,True{})
      +partial = Terms.add_label(~lift,holes,False{},even,rest)
      +subtotal = Laws.contribution(~mass,domain,holes,False{},even,target)
      verified(~mass,~lift,~exact,domain,tree,k,1n+holes,Terms.pair(~lift,tree,holes,rest),
        Laws.contribution(~mass,domain,holes,True{},odd,subtotal),
        add_label(~mass,~lift,~exact,domain,holes,True{},odd,partial,subtotal,
          add_label(~mass,~lift,~exact,domain,holes,False{},even,rest,target,same_rest)))

def Laws.codec_roof_reference_terms_total(mass,lift,exact,domain,tree,count,holes,rest):
  verified(~mass,~lift,~exact,domain,tree,count,holes,rest,Sum.total(~mass,domain,rest),{==})

def sum_view(~mass: Digits.Number -> Nat,~lift: Nat -> Digits.Number,
  ~exact: @+n: Nat -> {mass(lift(1n+n)) == 1n+n : Nat},
  ~deposit: @+pass: Bool -> @+a: Digits.Number -> @+b: Digits.Number ->
    {mass(Count.finish_one(pass,b,a)) == Nat.add(mass(a),Bool.pick(Nat,pass,mass(b),0n)) : Nat},
  ~combine: @+prior: Digits.Number -> @+upper: Digits.Number -> @+lower: Digits.Number ->
    {mass(Band.accumulate(prior,upper,lower)) == Nat.add(mass(prior),Nat.mul(mass(upper),mass(lower))) : Nat},
  -table: Array<Nat>,+domain: Sum.Domain,+cap: Nat,+initial: Digits.Number,+zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  checked: Terms.ReferenceView(~lift,table,cap)) -> Laws.ReferenceTotal(~mass,~lift,table,domain,cap,initial):
  (+tree,(same,emitted)) = checked
  +count : Nat = 1n+Native.max_holes(cap)
  -actual = Laws.readout(~lift,table,cap)
  +terms = Terms.paired_terms(~lift,count,tree,0n,[])
  +expected = Nat.add(mass(initial),Sum.total(~mass,domain,terms))
  +wanted = Nat.add(mass(initial),Laws.score(~mass,domain,tree,count,0n,0n))
  -cache = Sum.cache(domain)
  (tree,(same,SumProof.adapt(~Band.Cache,~mass,cache,Band.sum(actual,cache,initial),Band.sum(terms,cache,initial),expected,wanted,
    Equal.cong(+List<Band.Upper>,Band.Cache & Digits.Number,upper => Band.sum(upper,cache,initial),actual,terms,emitted),
    Equal.cong(Nat,Nat,n => Nat.add(mass(initial),n),Sum.total(~mass,domain,terms),Laws.score(~mass,domain,tree,count,0n,0n),
      Laws.codec_roof_reference_terms_total(~mass,~lift,~exact,domain,tree,count,0n,[])),
    Sum.codec_roof_band_sum_exact(~mass,~deposit,~combine,domain,terms,initial,zero))))

def Laws.codec_roof_reference_band_sum_exact(mass,lift,exact,deposit,combine,table,domain,cap,initial,zero):
  sum_view(~mass,~lift,~exact,~deposit,~combine,table,domain,cap,initial,zero,Terms.codec_roof_reference_view(~lift,table,cap))
