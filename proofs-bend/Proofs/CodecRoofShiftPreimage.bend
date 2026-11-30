import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofWeights.bend as WeightProof
import ./CodecRoofWeightsLaws.bend as Weight
import ./Arithmetic.bend as A
import ./CodecRoofBandDecision.bend as Decision
import ./CodecRoofShiftPreimageLaws.bend as Laws

def preimage(+extra: Nat,+wanted: Nat,+holes: Nat) ->
  {Nat.is_eq(Nat.add(extra,holes),wanted) ==
    Bool.and(Nat.is_le(extra,wanted),Nat.is_eq(holes,Nat.sub(wanted,extra))) : Bool}:
  match extra wanted:
    case 0n 0n: {==}
    case 0n 1n+k: {==}
    case 1n+k 0n: {==}
    case 1n+k 1n+j: preimage(k,j,holes)

def cap_at(+value: Nat,+wanted: Nat,+cap: Nat,tag: Bool,seen: {Nat.is_eq(value,wanted) == tag : Bool}) ->
  {Bool.and(tag,Nat.is_le(value,cap)) == Bool.and(tag,Nat.is_le(wanted,cap)) : Bool}:
  match tag:
    case False{}: {==}
    case True{}: Equal.cong(Nat,Bool,x => Nat.is_le(x,cap),value,wanted,Decision.eq_nat_sound(value,wanted,seen))

def pick_twice(+gate: Bool,+hit: Bool,+value: Nat,+rest: Nat) ->
  {Bool.pick(Nat,gate,Nat.add(Bool.pick(Nat,hit,value,0n),rest),rest) ==
    Nat.add(Bool.pick(Nat,Bool.and(hit,gate),value,0n),rest) : Nat}:
  match gate hit:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def gate_order(+cost: Bool,+hit: Bool,+cap: Bool) ->
  {Bool.and(Bool.and(cost,hit),cap) == Bool.and(Bool.and(cost,cap),hit) : Bool}:
  match cost hit cap:
    case False{} _ _: {==}
    case True{} False{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} True{} True{}: {==}

def coefficient_hit(+extra: Nat,+wanted: Nat,+cap: Nat,+holes: Nat) ->
  {Bool.and(Nat.is_eq(Nat.add(holes,extra),wanted),Nat.is_le(Nat.add(holes,extra),cap)) ==
    Bool.and(Bool.and(Nat.is_le(extra,wanted),Nat.is_le(wanted,cap)),Nat.is_eq(holes,Nat.sub(wanted,extra))) : Bool}:
  +target = Nat.add(holes,extra)
  +hit = Nat.is_eq(target,wanted)
  +room = Nat.is_le(wanted,cap)
  +paid = Nat.is_le(extra,wanted)
  +saved = Nat.is_eq(holes,Nat.sub(wanted,extra))
  Equal.trans(Bool,Bool.and(hit,Nat.is_le(target,cap)),Bool.and(hit,room),Bool.and(Bool.and(paid,room),saved),
    cap_at(target,wanted,cap,hit,{==}),
    %A.add_comm(extra,holes) : {Bool.and(Nat.is_eq(_,wanted),room) == Bool.and(Bool.and(paid,room),saved) : Bool}
    %Equal.sym(Bool,Nat.is_eq(Nat.add(extra,holes),wanted),Bool.and(paid,saved),preimage(extra,wanted,holes)) : {Bool.and(_,room) == Bool.and(Bool.and(paid,room),saved) : Bool}
    gate_order(paid,saved,room))


def parity(~mass: Digits.Number -> Nat,+odd: Bool,+a: Digits.Number,+b: Digits.Number) -> Nat:
  mass(Bool.pick(Digits.Number,odd,b,a))

def head(~mass: Digits.Number -> Nat,+flip: Bool,+odd: Bool,+wanted: Nat,+holes: Nat,+a: Digits.Number,+b: Digits.Number) ->
  {Weight.coefficient_mass(~(_ => mass),0n,wanted,odd,Weights.shift_one(flip,holes,a,b)) ==
    Bool.pick(Nat,Nat.is_eq(holes,wanted),parity(~mass,Bool.xor(flip,odd),a,b),0n) : Nat}:
  match flip odd:
    case False{} _: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def pick_head(~mass: Digits.Number -> Nat,+gate: Bool,+flip: Bool,+odd: Bool,+wanted: Nat,+holes: Nat,
  +a: Digits.Number,+b: Digits.Number,+tail: +List<Weights.Bin>) ->
  {Laws.total(~mass,wanted,odd,Weights.prepend_if(gate,Weights.shift_one(flip,holes,a,b),tail)) ==
    Bool.pick(Nat,gate,Nat.add(Bool.pick(Nat,Nat.is_eq(holes,wanted),parity(~mass,Bool.xor(flip,odd),a,b),0n),
      Laws.total(~mass,wanted,odd,tail)),Laws.total(~mass,wanted,odd,tail)) : Nat}:
  match gate:
    case False{}: {==}
    case True{}: Equal.cong(Nat,Nat,n => Nat.add(n,Laws.total(~mass,wanted,odd,tail)),
      Weight.coefficient_mass(~(_ => mass),0n,wanted,odd,Weights.shift_one(flip,holes,a,b)),
      Bool.pick(Nat,Nat.is_eq(holes,wanted),parity(~mass,Bool.xor(flip,odd),a,b),0n),
      head(~mass,flip,odd,wanted,holes,a,b))

def include(~mass: Digits.Number -> Nat,+gate: Bool,+flip: Bool,+odd: Bool,+wanted: Nat,+holes: Nat,+a: Digits.Number,+b: Digits.Number,
  +tail: +List<Weights.Bin>) ->
  {Laws.total(~mass,wanted,odd,Weights.prepend_if(gate,Weights.shift_one(flip,holes,a,b),tail)) ==
    Nat.add(Bool.pick(Nat,Bool.and(Nat.is_eq(holes,wanted),gate),parity(~mass,Bool.xor(flip,odd),a,b),0n),Laws.total(~mass,wanted,odd,tail)) : Nat}:
  +rest = Laws.total(~mass,wanted,odd,tail)
  +hit = Nat.is_eq(holes,wanted)
  +value = parity(~mass,Bool.xor(flip,odd),a,b)
  Equal.trans(Nat,Laws.total(~mass,wanted,odd,Weights.prepend_if(gate,Weights.shift_one(flip,holes,a,b),tail)),
    Bool.pick(Nat,gate,Nat.add(Bool.pick(Nat,hit,value,0n),rest),rest),
    Nat.add(Bool.pick(Nat,Bool.and(hit,gate),value,0n),rest),
    pick_head(~mass,gate,flip,odd,wanted,holes,a,b,tail),
    pick_twice(gate,hit,value,rest))

def collect(+gate: Bool,+hit: Bool,+value: Nat,+rest: Nat) ->
  {Nat.add(Bool.pick(Nat,Bool.and(gate,hit),value,0n),Bool.pick(Nat,gate,rest,0n)) ==
    Bool.pick(Nat,gate,Nat.add(Bool.pick(Nat,hit,value,0n),rest),0n) : Nat}:
  match gate:
    case True{}: {==}
    case False{}: {==}

def zero_if(flag: Bool) -> {0n == Bool.pick(Nat,flag,0n,0n) : Nat}:
  match flag:
    case True{}: {==}
    case False{}: {==}

def Laws.codec_roof_weight_shift_preimage(mass,extra,wanted,cap,flip,odd,bins):
  match bins:
    case Nil{}:
      +allow = Bool.and(Nat.is_le(extra,wanted),Nat.is_le(wanted,cap))
      zero_if(allow)
    case Con{Weights.Bin{+holes,+a,+b},+tail}:
      +new = Nat.add(holes,extra)
      +eligible = Nat.is_le(new,cap)
      +shifted_tail = Weights.shift(tail,extra,flip,cap)
      +sum = Laws.total(~mass,wanted,odd,shifted_tail)
      +old_hit = Bool.and(Nat.is_eq(new,wanted),eligible)
      +allow = Bool.and(Nat.is_le(extra,wanted),Nat.is_le(wanted,cap))
      +label = Nat.sub(wanted,extra)
      +parity_bit = Bool.xor(flip,odd)
      +hit = Nat.is_eq(holes,label)
      +value = parity(~mass,parity_bit,a,b)
      +tail_src = Laws.total(~mass,label,parity_bit,tail)
      Equal.trans(Nat,Laws.total(~mass,wanted,odd,Weights.shift(bins,extra,flip,cap)),
        Nat.add(Bool.pick(Nat,old_hit,value,0n),sum),Laws.source(~mass,extra,wanted,cap,flip,odd,bins),
        include(~mass,eligible,flip,odd,wanted,new,a,b,shifted_tail),
        %Equal.sym(Bool,old_hit,Bool.and(allow,hit),coefficient_hit(extra,wanted,cap,holes)) :
          {Nat.add(Bool.pick(Nat,_,value,0n),sum) == Laws.source(~mass,extra,wanted,cap,flip,odd,bins) : Nat}
        %Equal.sym(Nat,sum,Bool.pick(Nat,allow,tail_src,0n),Laws.codec_roof_weight_shift_preimage(~mass,extra,wanted,cap,flip,odd,tail)) :
          {Nat.add(Bool.pick(Nat,Bool.and(allow,hit),value,0n),_) == Laws.source(~mass,extra,wanted,cap,flip,odd,bins) : Nat}
        collect(allow,hit,value,tail_src))
