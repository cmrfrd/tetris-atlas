import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofEmitLaws.bend as Emit
import ./CodecRoofEmit.bend as E
import ./CodecRoofSpanWrite.bend as Observe
import ./CodecArrayAddressLaws.bend as Addr
import ./Bits.bend as Bits
import ./CodecRoofWeightsLaws.bend as Spectrum
import ./CodecRoofWeights.bend as WeightProof
import ./CodecDigitsLaws.bend as Number
import ./CodecDigits.bend as NumberProof
import ./Arithmetic.bend as A

import ./CodecRoofEmitMassLaws.bend as Laws

def paired_match(+left: Nat,+right: Nat,+left_odd: Bool,+right_odd: Bool) ->
  {Nat.is_eq(Laws.slot(left,left_odd),Laws.slot(right,right_odd)) ==
    Bool.and(Nat.is_eq(left,right),Bool.not(Bool.xor(left_odd,right_odd))) : Bool}:
  match left right left_odd right_odd:
    case 0n 0n False{} False{}: {==}
    case 0n 0n True{} False{}: {==}
    case 0n 0n False{} True{}: {==}
    case 0n 0n True{} True{}: {==}
    case 0n 1n+k False{} False{}: {==}
    case 0n 1n+k False{} True{}: {==}
    case 0n 1n+k True{} False{}: {==}
    case 0n 1n+k True{} True{}: {==}
    case 1n+k 0n False{} False{}: {==}
    case 1n+k 0n False{} True{}: {==}
    case 1n+k 0n True{} False{}: {==}
    case 1n+k 0n True{} True{}: {==}
    case 1n++p 1n++q False{} False{}: paired_match(p,q,False{},False{})
    case 1n++p 1n++q False{} True{}: paired_match(p,q,False{},True{})
    case 1n++p 1n++q True{} False{}: paired_match(p,q,True{},False{})
    case 1n++p 1n++q True{} True{}: paired_match(p,q,True{},True{})

def value_conditional(~add: Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  hit: Bool,+old: Digits.Number,+moved: Digits.Number) ->
  {mass(Bool.pick(Digits.Number,hit,add(old,moved),old)) ==
    Nat.add(mass(old),Bool.pick(Nat,hit,mass(moved),0n)) : Nat}:
  match hit:
    case True{}: sum(old,moved)
    case False{}: Equal.sym(Nat,Nat.add(mass(old),0n),mass(old),A.add_zero(mass(old)))

def and_right_true(test: Bool) -> {Bool.and(test,True{}) == test : Bool}:
  match test:
    case True{}: {==}
    case False{}: {==}

def and_right_false(test: Bool) -> {Bool.and(test,False{}) == False{} : Bool}:
  match test:
    case True{}: {==}
    case False{}: {==}

def lane_even(~mass: Digits.Number -> Nat,+holes: Nat,+wanted: Nat,+even: Digits.Number,+uneven: Digits.Number,
  first: {Nat.is_eq(Laws.slot(holes,False{}),Laws.slot(wanted,False{})) == Bool.and(Nat.is_eq(holes,wanted),True{}) : Bool},
  second: {Nat.is_eq(Laws.slot(holes,True{}),Laws.slot(wanted,False{})) == Bool.and(Nat.is_eq(holes,wanted),False{}) : Bool}) ->
  {Nat.add(
    Bool.pick(Nat,Nat.is_eq(Laws.slot(holes,False{}),Laws.slot(wanted,False{})),mass(even),0n),
    Bool.pick(Nat,Nat.is_eq(Laws.slot(holes,True{}),Laws.slot(wanted,False{})),mass(uneven),0n)) ==
    Laws.choose_contribution(~mass,holes,wanted,False{},even,uneven) : Nat}:
  +tag = Nat.is_eq(holes,wanted)
  +a = Nat.is_eq(Laws.slot(holes,False{}),Laws.slot(wanted,False{}))
  +b = Nat.is_eq(Laws.slot(holes,True{}),Laws.slot(wanted,False{}))
  +yes = Bool.pick(Nat,tag,mass(even),0n)
  +tail = Bool.pick(Nat,b,mass(uneven),0n)
  Equal.trans(Nat,Nat.add(Bool.pick(Nat,a,mass(even),0n),tail),Nat.add(yes,tail),yes,
    Equal.cong(Bool,Nat,x => Nat.add(Bool.pick(Nat,x,mass(even),0n),tail),a,tag,Equal.trans(Bool,a,Bool.and(tag,True{}),tag,first,and_right_true(tag))),
    Equal.trans(Nat,Nat.add(yes,tail),Nat.add(yes,0n),yes,
      Equal.cong(Bool,Nat,x => Nat.add(yes,Bool.pick(Nat,x,mass(uneven),0n)),b,False{},
        Equal.trans(Bool,b,Bool.and(tag,False{}),False{},second,and_right_false(tag))),A.add_zero(yes)))

def lane_odd(~mass: Digits.Number -> Nat,+holes: Nat,+wanted: Nat,+even: Digits.Number,+uneven: Digits.Number,
  first: {Nat.is_eq(Laws.slot(holes,False{}),Laws.slot(wanted,True{})) == Bool.and(Nat.is_eq(holes,wanted),False{}) : Bool},
  second: {Nat.is_eq(Laws.slot(holes,True{}),Laws.slot(wanted,True{})) == Bool.and(Nat.is_eq(holes,wanted),True{}) : Bool}) ->
  {Nat.add(
    Bool.pick(Nat,Nat.is_eq(Laws.slot(holes,False{}),Laws.slot(wanted,True{})),mass(even),0n),
    Bool.pick(Nat,Nat.is_eq(Laws.slot(holes,True{}),Laws.slot(wanted,True{})),mass(uneven),0n)) ==
    Laws.choose_contribution(~mass,holes,wanted,True{},even,uneven) : Nat}:
  +tag = Nat.is_eq(holes,wanted)
  +a = Nat.is_eq(Laws.slot(holes,False{}),Laws.slot(wanted,True{}))
  +b = Nat.is_eq(Laws.slot(holes,True{}),Laws.slot(wanted,True{}))
  +tail = Bool.pick(Nat,b,mass(uneven),0n)
  Equal.trans(Nat,Nat.add(Bool.pick(Nat,a,mass(even),0n),tail),tail,Bool.pick(Nat,tag,mass(uneven),0n),
    Equal.cong(Bool,Nat,x => Nat.add(Bool.pick(Nat,x,mass(even),0n),tail),a,False{},Equal.trans(Bool,a,Bool.and(tag,False{}),False{},first,and_right_false(tag))),
    Equal.cong(Bool,Nat,x => Bool.pick(Nat,x,mass(uneven),0n),b,tag,Equal.trans(Bool,b,Bool.and(tag,True{}),tag,second,and_right_true(tag))))

def lane_sum(~mass: Digits.Number -> Nat,
  +holes: Nat,+wanted: Nat,+odd: Bool,+even: Digits.Number,+uneven: Digits.Number) ->
  {Nat.add(
    Bool.pick(Nat,Nat.is_eq(Laws.slot(holes,False{}),Laws.slot(wanted,odd)),mass(even),0n),
    Bool.pick(Nat,Nat.is_eq(Laws.slot(holes,True{}),Laws.slot(wanted,odd)),mass(uneven),0n)) ==
    Laws.choose_contribution(~mass,holes,wanted,odd,even,uneven) : Nat}:
  match odd:
    case False{}: lane_even(~mass,holes,wanted,even,uneven,
      paired_match(holes,wanted,False{},False{}),paired_match(holes,wanted,True{},False{}))
    case True{}: lane_odd(~mass,holes,wanted,even,uneven,
      paired_match(holes,wanted,False{},True{}),paired_match(holes,wanted,True{},True{}))


def charge_pair(~mass: Digits.Number -> Nat,
  +read: U32,+holes: Nat,+wanted: Nat,+odd: Bool,+even: Digits.Number,+uneven: Digits.Number,
  +exact: {U32.to_nat(read) == Laws.slot(wanted,odd) : Nat}) ->
  {Nat.add(Bool.pick(Nat,Nat.is_eq(Laws.slot(holes,False{}),U32.to_nat(read)),mass(even),0n),
    Bool.pick(Nat,Nat.is_eq(Laws.slot(holes,True{}),U32.to_nat(read)),mass(uneven),0n)) ==
    Laws.choose_contribution(~mass,holes,wanted,odd,even,uneven) : Nat}:
  +first = Laws.slot(holes,False{})
  +second = Laws.slot(holes,True{})
  +before = U32.to_nat(read)
  +after = Laws.slot(wanted,odd)
  +initial = Bool.pick(Nat,Nat.is_eq(first,before),mass(even),0n)
  +tail = Bool.pick(Nat,Nat.is_eq(second,before),mass(uneven),0n)
  +left = Bool.pick(Nat,Nat.is_eq(first,after),mass(even),0n)
  +right = Bool.pick(Nat,Nat.is_eq(second,after),mass(uneven),0n)
  Equal.trans(Nat,Nat.add(initial,tail),Nat.add(left,right),Laws.choose_contribution(~mass,holes,wanted,odd,even,uneven),
    Equal.cong(Nat,Nat,x => Nat.add(Bool.pick(Nat,Nat.is_eq(first,x),mass(even),0n),Bool.pick(Nat,Nat.is_eq(second,x),mass(uneven),0n)),before,after,exact),
    lane_sum(~mass,holes,wanted,odd,even,uneven))

def pair_value(~add: Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +read: U32,+holes: Nat,+wanted: Nat,+odd: Bool,+even: Digits.Number,+uneven: Digits.Number,+start: Digits.Number,
  exact: {U32.to_nat(read) == Laws.slot(wanted,odd) : Nat}) ->
  {mass(Emit.expected_pair(~add,holes,read,even,uneven,start)) ==
    Nat.add(mass(start),Laws.choose_contribution(~mass,holes,wanted,odd,even,uneven)) : Nat}:
  +hits_even = Nat.is_eq(Laws.slot(holes,False{}),U32.to_nat(read))
  +hits_odd = Nat.is_eq(Laws.slot(holes,True{}),U32.to_nat(read))
  +first = Bool.pick(Digits.Number,hits_even,add(start,even),start)
  +a = Bool.pick(Nat,hits_even,mass(even),0n)
  +b = Bool.pick(Nat,hits_odd,mass(uneven),0n)
  +both = Nat.add(a,b)
  +expected = Laws.choose_contribution(~mass,holes,wanted,odd,even,uneven)
  +charged = Nat.add(Nat.add(mass(start),a),b)
  Equal.trans(Nat,mass(Emit.expected_pair(~add,holes,read,even,uneven,start)),charged,Nat.add(mass(start),expected),
    Equal.trans(Nat,mass(Emit.expected_pair(~add,holes,read,even,uneven,start)),Nat.add(mass(first),b),charged,
      value_conditional(~add,~mass,~sum,hits_odd,first,uneven),
      Equal.cong(Nat,Nat,n => Nat.add(n,b),mass(first),Nat.add(mass(start),a),value_conditional(~add,~mass,~sum,hits_even,start,even))),
    Equal.trans(Nat,charged,Nat.add(mass(start),both),Nat.add(mass(start),expected),
      A.add_assoc(mass(start),a,b),
      Equal.cong(Nat,Nat,n => Nat.add(mass(start),n),both,expected,charge_pair(~mass,read,holes,wanted,odd,even,uneven,exact))))

def emitted_value(~add: Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +bins: +List<Weights.Bin>,+read: U32,+wanted: Nat,+odd: Bool,+start: Digits.Number,
  +exact: {U32.to_nat(read) == Laws.slot(wanted,odd) : Nat}) ->
  {mass(Emit.value_after(~add,read,bins,start)) == Nat.add(mass(start),Laws.mass_total(~mass,wanted,odd,bins)) : Nat}:
  match bins:
    case Nil{}: Equal.sym(Nat,Nat.add(mass(start),0n),mass(start),A.add_zero(mass(start)))
    case Con{Weights.Bin{+holes,+even,+uneven},+rest}:
      +next = Emit.expected_pair(~add,holes,read,even,uneven,start)
      +prior = mass(start)
      +step = Laws.choose_contribution(~mass,holes,wanted,odd,even,uneven)
      +tail = Laws.mass_total(~mass,wanted,odd,rest)
      +used = Nat.add(prior,step)
      Equal.trans(Nat,mass(Emit.value_after(~add,read,rest,next)),Nat.add(mass(next),tail),Nat.add(prior,Nat.add(step,tail)),
        emitted_value(~add,~mass,~sum,rest,read,wanted,odd,next,exact),
        Equal.trans(Nat,Nat.add(mass(next),tail),Nat.add(used,tail),Nat.add(prior,Nat.add(step,tail)),
          Equal.cong(Nat,Nat,n => Nat.add(n,tail),mass(next),used,pair_value(~add,~mass,~sum,read,holes,wanted,odd,even,uneven,start,exact)),
          A.add_assoc(prior,step,tail)))

def Laws.codec_roof_emit_bucket_additive(add,mass,sum,bins,table,depth,read,wanted,odd,old,scope,read_fit,exact,admitted,shape,known):
  -out = Weights.emit_with(~add,bins,table)
  +next = Emit.value_after(~add,read,bins,old)
  Equal.trans(Nat,mass(Observe.value(Digits.Number,Array.get(Digits.Number,out,read))),mass(next),Nat.add(mass(old),Laws.mass_total(~mass,wanted,odd,bins)),
    Equal.cong(Array<Digits.Number> & Digits.Number,Nat,pair => mass(Observe.value(Digits.Number,pair)),
      Array.get(Digits.Number,out,read),(out,next),
      Emit.codec_roof_emit_read_exact(~add,bins,table,depth,read,old,scope,read_fit,admitted,shape,known)),
    emitted_value(~add,~mass,~sum,bins,read,wanted,odd,old,exact))

def standard_mass_total(~base: Nat,+wanted: Nat,+odd: Bool,+bins: +List<Weights.Bin>) ->
  {Laws.mass_total(~Number.value(base),wanted,odd,bins) == Spectrum.total(base,wanted,odd,bins) : Nat}:
  match bins:
    case Nil{}: {==}
    case Con{Weights.Bin{+holes,+even,+uneven},+rest}:
      +head = Spectrum.coefficient(base,wanted,odd,Weights.Bin{holes,even,uneven})
      Equal.cong(Nat,Nat,n => Nat.add(head,n),Laws.mass_total(~Number.value(base),wanted,odd,rest),Spectrum.total(base,wanted,odd,rest),
        standard_mass_total(~base,wanted,odd,rest))

def Laws.codec_roof_emit_bucket_at_radix(quota,bins,table,depth,read,wanted,odd,old,scope,read_fit,exact,admitted,shape,known):
  +base : Nat = 1n+quota
  -out = Weights.emit_with(~Digits.add_at(1n+quota),bins,table)
  +old_mass = Number.value(base,old)
  +sum = Laws.mass_total(~Number.value(1n+quota),wanted,odd,bins)
  +total = Spectrum.total(base,wanted,odd,bins)
  Equal.trans(Nat,Number.value(base,Observe.value(Digits.Number,Array.get(Digits.Number,out,read))),Nat.add(old_mass,sum),Nat.add(old_mass,total),
    Laws.codec_roof_emit_bucket_additive(~Digits.add_at(1n+quota),~Number.value(1n+quota),~Number.codec_digits_add_exact(quota),bins,table,depth,read,wanted,odd,old,
      scope,read_fit,exact,admitted,shape,known),
    Equal.cong(Nat,Nat,n => Nat.add(old_mass,n),sum,total,standard_mass_total(~(1n+quota),wanted,odd,bins)))
