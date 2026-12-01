import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayAddress.bend as ArrayProof
import ./CodecArrayAddressLaws.bend as ArrayModel
import ./CodecArrayUpdate.bend as View
import ./CodecArrayUpdateLaws.bend as Update
import ./CodecHistogram.bend as HistProof
import ./CodecHistogramLaws.bend as Hist
import ./CodecHistogramMasked.bend as MaskProof
import ./CodecHistogramMaskedLaws.bend as Mask
import ./CodecRoofLowerAddress.bend as AddressProof
import ./CodecRoofLowerAddressLaws.bend as Address
import ./CodecRoofLowerLayerLaws.bend as Layer
import ./CodecRoofLowerScatter.bend as ScatterProof
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofLowerSupportLaws.bend as Laws

def below_distinct(+a: Nat,+b: Nat,below: {Nat.is_le(1n+a,b) == True{} : Bool}) -> {Nat.is_eq(a,b) == False{} : Bool}:
  match a b:
    case 0n 0n: Empty.absurd({Nat.is_eq(0n,0n) == False{} : Bool},A.false_true(below))
    case 0n 1n+k: {==}
    case 1n+k 0n: Empty.absurd({Nat.is_eq(1n+k,0n) == False{} : Bool},A.false_true(below))
    case 1n++a 1n++b: below_distinct(a,b,below)

def absent(+capacity: Nat,+wanted: Nat,+index: Nat,+amount: Nat,terms: +List<Count.Term>,
  +outside: {Nat.is_le(capacity,wanted) == True{} : Bool},fit: Address.Fits(capacity,index,terms)) ->
  {Address.count(wanted,index,amount,terms) == 0n : Nat}:
  match terms:
    case Nil{}: {==}
    case Con{Count.Term{+cells,0n},+rest}:
      +tail = Address.count(wanted,index,amount,rest)
      +head = Address.term(wanted,index,cells,0n,amount)
      AddressProof.replace_pair(head,tail,0n,0n,ScatterProof.zero_choice(Nat.is_eq(Nat.add(index,cells),wanted)),
        absent(capacity,wanted,index,amount,rest,outside,fit))
    case Con{Count.Term{+cells,1n++w},+rest}:
      (here,more) = fit
      +label = Nat.add(index,cells)
      +skip = below_distinct(label,wanted,A.le_trans(1n+label,capacity,wanted,here,outside))
      +tail = Address.count(wanted,index,amount,rest)
      +head = Address.term(wanted,index,cells,1n+w,amount)
      AddressProof.replace_pair(head,tail,0n,0n,
        Equal.cong(Bool,Nat,b => Bool.pick(Nat,b,Nat.mul(1n+w,amount),0n),Nat.is_eq(label,wanted),False{},skip),
        absent(capacity,wanted,index,amount,rest,outside,more))

def absent_source(+capacity: Nat,+wanted: Nat,+index: Nat,amount: Nat,+terms: +List<Count.Term>,
  +outside: {Nat.is_le(capacity,wanted) == True{} : Bool},fit: Address.LiveFits(capacity,index,amount,terms)) ->
  {Address.count(wanted,index,amount,terms) == 0n : Nat}:
  match amount:
    case 0n: AddressProof.logical_empty(wanted,index,terms)
    case 1n+k: absent(capacity,wanted,index,1n+k,terms,outside,fit)

def absent_layer(~mass: Digits.Number -> Nat,+capacity: Nat,+wanted: Nat,left: Nat,+index: Nat,+source: View.Tree<Digits.Number>,
  +terms: +List<Count.Term>,+outside: {Nat.is_le(capacity,wanted) == True{} : Bool},
  fit: Address.LayerFits(~mass,capacity,left,index,source,terms)) ->
  {Address.layer_count(~mass,wanted,left,index,source,terms) == 0n : Nat}:
  match left:
    case 0n: {==}
    case 1n++k:
      (here,more) = fit
      +amount = mass(Layer.coefficient(source,index))
      AddressProof.replace_pair(Address.count(wanted,index,amount,terms),
        Address.layer_count(~mass,wanted,k,1n+index,source,terms),0n,0n,
        absent_source(capacity,wanted,index,amount,terms,outside,here),
        absent_layer(~mass,capacity,wanted,k,1n+index,source,terms,outside,more))

def Laws.codec_roof_lower_row_count_past_support(mass,limit,left,index,source,width,row,wanted,outside,supported):
  +capacity = Nat.add(limit,width)
  absent_layer(~mass,capacity,wanted,left,index,source,Count.factor(width,row),outside,
    Address.codec_roof_lower_layer_fits_from_support(~mass,capacity,limit,left,index,source,width,row,A.le_refl(capacity),supported))

def zero_ready(~mass: Digits.Number -> Nat,+depth: Nat,+at: U32,zero: {mass(Digits.NumberZero{}) == 0n : Nat}) ->
  Scatter.Ready(~mass,depth,at,0n,Laws.zeroes(depth)):
  (ArrayModel.codec_array_allocate_depth(Digits.Number,depth,Digits.NumberZero{}),
    Equal.trans(Nat,Scatter.read(~mass,at,Laws.zeroes(depth)),mass(Digits.NumberZero{}),0n,
      ScatterProof.known_read(~mass,at,Laws.zeroes(depth),Digits.NumberZero{},
        Hist.codec_histogram_uniform_read(Digits.Number,depth,Digits.NumberZero{},at)),zero))

def Laws.codec_roof_lower_fresh_row_exact(mass,sum,scale,depth,limit,left,source,width,row,wanted,scope,inside,room,zero,supported):
  Address.codec_roof_lower_layer_unmasked(~mass,~sum,~scale,Count.factor(width,row),left,0n,source,Laws.zeroes(depth),
    depth,wanted,0n,scope,inside,zero,
    Address.codec_roof_lower_layer_fits_from_support(~mass,Bits.word_range(depth),limit,left,0n,source,width,row,room,supported),
    zero_ready(~mass,depth,U32.from_nat(wanted),zero))

def seed_value(~mass: Digits.Number -> Nat,hit: Bool,+old: Digits.Number,
  one: {mass(Digits.single(1n)) == 1n : Nat},zero: {mass(old) == 0n : Nat}) ->
  {mass(Bool.pick(Digits.Number,hit,Digits.single(1n),old)) == Bool.pick(Nat,hit,1n,0n) : Nat}:
  match hit:
    case False{}: zero
    case True{}: one

def seed_bit(wanted: Nat) ->
  {Bool.pick(Nat,Nat.is_eq(0n,wanted),1n,0n) == Laws.empty_coefficient(wanted) : Nat}:
  match wanted:
    case 0n: {==}
    case 1n+k: {==}

def seed_observed(~mass: Digits.Number -> Nat,+depth: Nat,+wanted: Nat,-before: Array<Digits.Number>,-after: Array<Digits.Number>,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+inside: {Nat.is_le(1n+wanted,Bits.word_range(depth)) == True{} : Bool},
  initial: {Scatter.read(~mass,U32.from_nat(wanted),before) == 0n : Nat},one: {mass(Digits.single(1n)) == 1n : Nat},
  proof: Mask.MaskedEffect(~Digits.Number,~(_ => new => new),depth,before,after,0,U32.from_nat(wanted),Digits.single(1n))) ->
  {Scatter.read(~mass,U32.from_nat(wanted),after) == Laws.empty_coefficient(wanted) : Nat}:
  (+old,(original,updated)) = proof
  +at = U32.from_nat(wanted)
  +hit = Mask.same_address(depth,0,at)
  +observed = Bool.pick(Digits.Number,hit,Digits.single(1n),old)
  +picked = Bool.pick(Nat,hit,1n,0n)
  +old_zero = Equal.trans(Nat,mass(old),Scatter.read(~mass,at,before),0n,
    Equal.sym(Nat,Scatter.read(~mass,at,before),mass(old),ScatterProof.known_read(~mass,at,before,old,original)),initial)
  +same = AddressProof.read_match(depth,0n,wanted,scope,A.lt_succ_le(0n,Bits.word_range(depth),ArrayProof.positive_width(depth)),inside)
  Equal.trans(Nat,Scatter.read(~mass,at,after),mass(observed),Laws.empty_coefficient(wanted),
    ScatterProof.known_read(~mass,at,after,observed,updated),
    Equal.trans(Nat,mass(observed),picked,Laws.empty_coefficient(wanted),seed_value(~mass,hit,old,one,old_zero),
      Equal.trans(Nat,picked,Bool.pick(Nat,Nat.is_eq(0n,wanted),1n,0n),Laws.empty_coefficient(wanted),
        Equal.cong(Bool,Nat,b => Bool.pick(Nat,b,1n,0n),hit,Nat.is_eq(0n,wanted),same),seed_bit(wanted))))

def seed_from_view(~mass: Digits.Number -> Nat,+depth: Nat,+wanted: Nat,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+inside: {Nat.is_le(1n+wanted,Bits.word_range(depth)) == True{} : Bool},
  zero: {mass(Digits.NumberZero{}) == 0n : Nat},one: {mass(Digits.single(1n)) == 1n : Nat},view: View.Snapshot(Digits.Number,Laws.zeroes(depth))) ->
  Scatter.Ready(~mass,depth,U32.from_nat(wanted),Laws.empty_coefficient(wanted),Laws.seed(depth)):
  (+tree,+same) = view
  +at = U32.from_nat(wanted)
  +one_digit = Digits.single(1n)
  -before = View.build(Digits.Number,tree)
  -after = Array.set(Digits.Number,before,0,one_digit)
  +shape = ArrayProof.transport_depth(Digits.Number,depth,before,Laws.zeroes(depth),same,
    ArrayModel.codec_array_allocate_depth(Digits.Number,depth,Digits.NumberZero{}))
  +initial = Equal.trans(Nat,Scatter.read(~mass,at,before),Scatter.read(~mass,at,Laws.zeroes(depth)),0n,
    Equal.cong(Array<Digits.Number>,Nat,Scatter.read(~mass,at),before,Laws.zeroes(depth),same),
    Equal.trans(Nat,Scatter.read(~mass,at,Laws.zeroes(depth)),mass(Digits.NumberZero{}),0n,
      ScatterProof.known_read(~mass,at,Laws.zeroes(depth),Digits.NumberZero{},
        Hist.codec_histogram_uniform_read(Digits.Number,depth,Digits.NumberZero{},at)),zero))
  %same : Scatter.Ready(~mass,depth,at,Laws.empty_coefficient(wanted),Array.set(Digits.Number,_,0,one_digit))
  (ArrayModel.codec_array_set_preserves_depth(~Digits.Number,depth,View.build(Digits.Number,tree),0,one_digit,shape),
    seed_observed(~mass,depth,wanted,before,after,scope,inside,initial,one,
      MaskProof.observe(~Digits.Number,~(_ => new => new),depth,before,after,0,at,one_digit,
        Update.codec_array_set_read_exact(~Digits.Number,View.build(Digits.Number,tree),0,at,one_digit),
        MaskProof.match_masked(Digits.Number,tree,depth,0,at,scope,shape))))

def Laws.codec_roof_lower_seed_exact(mass,depth,wanted,scope,inside,zero,one):
  seed_from_view(~mass,depth,wanted,scope,inside,zero,one,View.snapshot(Digits.Number,Laws.zeroes(depth)))
