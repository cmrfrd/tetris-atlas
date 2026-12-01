import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofBandSum.bend as SumProof
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofTerms.bend as TermsProof
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofBandPairsLaws.bend as Laws

def add_label(~mass: Digits.Number -> Nat,+domain: Sum.Domain,+holes: Nat,+odd: Bool,value: Digits.Number,
  +rest: +List<Band.Upper>,zero: {mass(Digits.NumberZero{}) == 0n : Nat}) ->
  {Sum.total(~mass,domain,Terms.add_label(holes,odd,value,rest)) ==
    Nat.add(Nat.mul(mass(value),Sum.lower(~mass,domain,holes,Terms.parity(odd))),Sum.total(~mass,domain,rest)) : Nat}:
  match value:
    case Digits.NumberZero{}:
      +lower = Sum.lower(~mass,domain,holes,Terms.parity(odd))
      +remaining = Sum.total(~mass,domain,rest)
      Equal.cong(Nat,Nat,n => Nat.add(Nat.mul(n,lower),remaining),0n,mass(Digits.NumberZero{}),
        Equal.sym(Nat,mass(Digits.NumberZero{}),0n,zero))
    case Digits.NumberDigit{_,_}: {==}

def same_label(~mass: Digits.Number -> Nat,+domain: Sum.Domain,+holes: Nat,+odd: Bool,
  +left: Digits.Number,+right: Digits.Number,+rest_a: +List<Band.Upper>,+rest_b: +List<Band.Upper>,
  +zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  exact: {mass(left) == mass(right) : Nat},same_rest: {Sum.total(~mass,domain,rest_a) == Sum.total(~mass,domain,rest_b) : Nat}) ->
  {Sum.total(~mass,domain,Terms.add_label(holes,odd,left,rest_a)) ==
    Sum.total(~mass,domain,Terms.add_label(holes,odd,right,rest_b)) : Nat}:
  +weight = Sum.lower(~mass,domain,holes,Terms.parity(odd))
  +saved_a = Sum.total(~mass,domain,rest_a)
  +saved_b = Sum.total(~mass,domain,rest_b)
  +value_a = Nat.mul(mass(left),weight)
  +value_b = Nat.mul(mass(right),weight)
  +actual_a = Sum.total(~mass,domain,Terms.add_label(holes,odd,left,rest_a))
  +actual_b = Sum.total(~mass,domain,Terms.add_label(holes,odd,right,rest_b))
  +after_a = Nat.add(value_a,saved_a)
  +after_b = Nat.add(value_b,saved_b)
  +step = Nat.add(value_b,saved_a)
  Equal.trans(Nat,actual_a,after_a,actual_b,add_label(~mass,domain,holes,odd,left,rest_a,zero),
    Equal.trans(Nat,after_a,after_b,actual_b,
      Equal.trans(Nat,after_a,step,after_b,
        Equal.cong(Nat,Nat,n => Nat.add(Nat.mul(n,weight),saved_a),mass(left),mass(right),exact),
        Equal.cong(Nat,Nat,n => Nat.add(value_b,n),saved_a,saved_b,same_rest)),
      Equal.sym(Nat,actual_b,after_b,add_label(~mass,domain,holes,odd,right,rest_b,zero))))

def Laws.codec_roof_paired_band_total_agrees(mass,domain,left,right,count,holes,left_rest,right_rest,zero,same,rest):
  match count:
    case 0n: rest
    case 1n+k:
      (even,(odd,later)) = same
      +even_at = Bucket.slot(holes,False{})
      +odd_at = Bucket.slot(holes,True{})
      +left_even = Terms.at(left,even_at)
      +right_even = Terms.at(right,even_at)
      +left_pending = Terms.add_label(holes,False{},left_even,left_rest)
      +right_pending = Terms.add_label(holes,False{},right_even,right_rest)
      Laws.codec_roof_paired_band_total_agrees(~mass,domain,left,right,k,1n+holes,
        Terms.add_bucket_pair(left,holes,left_rest),Terms.add_bucket_pair(right,holes,right_rest),zero,later,
        same_label(~mass,domain,holes,True{},Terms.at(left,odd_at),Terms.at(right,odd_at),left_pending,right_pending,zero,odd,
          same_label(~mass,domain,holes,False{},left_even,right_even,left_rest,right_rest,zero,even,rest)))

def observed(~mass: Digits.Number -> Nat,-cache: Band.Cache,-result: Band.Cache & Digits.Number,-expected: Nat,
  checked: Sum.Counted(~Band.Cache,~mass,cache,result,expected)) ->
  {Laws.result_mass(~mass,result) == expected : Nat}:
  (+value,(finished,exact)) = checked
  Equal.trans(Nat,Laws.result_mass(~mass,result),mass(value),expected,
    Equal.cong(Band.Cache & Digits.Number,Nat,Laws.result_mass(~mass),result,(cache,value),finished),exact)

def Laws.codec_roof_paired_band_sum_agrees(mass,deposit,combine,domain,left,right,count,holes,initial,zero,same):
  +upper_left = Terms.paired_terms(count,left,holes,[])
  +upper_right = Terms.paired_terms(count,right,holes,[])
  +base = mass(initial)
  +wanted_left = Nat.add(base,Sum.total(~mass,domain,upper_left))
  +wanted_right = Nat.add(base,Sum.total(~mass,domain,upper_right))
  +actual_left = Laws.scored(~mass,domain,left,count,holes,initial)
  +actual_right = Laws.scored(~mass,domain,right,count,holes,initial)
  +first = observed(~mass,Sum.cache(domain),Band.sum(upper_left,Sum.cache(domain),initial),wanted_left,
    Sum.codec_roof_band_sum_exact(~mass,~deposit,~combine,domain,upper_left,initial,zero))
  +second = observed(~mass,Sum.cache(domain),Band.sum(upper_right,Sum.cache(domain),initial),wanted_right,
    Sum.codec_roof_band_sum_exact(~mass,~deposit,~combine,domain,upper_right,initial,zero))
  Equal.trans(Nat,actual_left,wanted_left,actual_right,first,
    Equal.trans(Nat,wanted_left,wanted_right,actual_right,
      Equal.cong(Nat,Nat,n => Nat.add(base,n),Sum.total(~mass,domain,upper_left),Sum.total(~mass,domain,upper_right),
        Laws.codec_roof_paired_band_total_agrees(~mass,domain,left,right,count,holes,[],[],zero,same,{==})),
      Equal.sym(Nat,actual_right,wanted_right,second)))
