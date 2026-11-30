import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./Arithmetic.bend as A
import ./CodecFactorOrder.bend as Order
import ./CodecRoofWeighted.bend as WeightedProof
import ./CodecRoofLabelScore.bend as LabelProof
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofWeights.bend as WeightProof
import ./CodecRoofWeightsLaws.bend as Coefficients
import ./CodecRoofTerminalObservation.bend as Terminal
import ./CodecRoofTerminalScoreLaws.bend as Laws

def zero_gate(accept: Bool) -> {0n == Bool.pick(Nat,accept,0n,0n) : Nat}:
  match accept:
    case False{}: {==}
    case True{}: {==}

def picked_bin(accept: Bool,same_holes: Bool,odd: Bool,+even: Nat,+uneven: Nat) ->
  {Nat.add(Nat.mul(even,Terminal.indicator(accept,same_holes,odd,False{})),
      Nat.mul(uneven,Terminal.indicator(accept,same_holes,odd,True{}))) ==
    Bool.pick(Nat,accept,Bool.pick(Nat,same_holes,Bool.pick(Nat,odd,uneven,even),0n),0n) : Nat}:
  match accept same_holes odd:
    case False{} _ _:
      %Equal.sym(Nat,Nat.mul(even,0n),0n,WeightedProof.scale_zero(even)) : {Nat.add(_,Nat.mul(uneven,0n)) == 0n : Nat}
      WeightedProof.scale_zero(uneven)
    case True{} False{} _:
      %Equal.sym(Nat,Nat.mul(even,0n),0n,WeightedProof.scale_zero(even)) : {Nat.add(_,Nat.mul(uneven,0n)) == 0n : Nat}
      WeightedProof.scale_zero(uneven)
    case True{} True{} False{}:
      %Equal.sym(Nat,Nat.mul(even,1n),even,Order.mul_one(even)) : {Nat.add(_,Nat.mul(uneven,0n)) == even : Nat}
      %Equal.sym(Nat,Nat.mul(uneven,0n),0n,WeightedProof.scale_zero(uneven)) : {Nat.add(even,_) == even : Nat}
      A.add_zero(even)
    case True{} True{} True{}:
      %Equal.sym(Nat,Nat.mul(even,0n),0n,WeightedProof.scale_zero(even)) : {Nat.add(_,Nat.mul(uneven,1n)) == uneven : Nat}
      Order.mul_one(uneven)

def picked_digits(~mass: Digits.Number -> Nat,+accept: Bool,+same_holes: Bool,odd: Bool,+even: Digits.Number,+uneven: Digits.Number) ->
  {Nat.add(Nat.mul(mass(even),Terminal.indicator(accept,same_holes,odd,False{})),
      Nat.mul(mass(uneven),Terminal.indicator(accept,same_holes,odd,True{}))) ==
    Bool.pick(Nat,accept,Bool.pick(Nat,same_holes,mass(Bool.pick(Digits.Number,odd,uneven,even)),0n),0n) : Nat}:
  match odd:
    case False{}: picked_bin(accept,same_holes,False{},mass(even),mass(uneven))
    case True{}: picked_bin(accept,same_holes,True{},mass(even),mass(uneven))

def Laws.codec_roof_terminal_bin_observation(mass,key,cap,border,holes,odd,bins):
  match bins:
    case Nil{}: zero_gate(Upper.terminal(Merge.cursor(key),cap,border))
    case Con{Weights.Bin{+label,+even,+uneven},+tail}:
      +accept = Upper.terminal(Merge.cursor(key),cap,border)
      +query : Terminal.Bin = Terminal.Bin{cap,border,holes,odd}
      +head = Coefficients.coefficient_mass(~(_ => mass),0n,holes,odd,Weights.Bin{label,even,uneven})
      +rest = Coefficients.total_mass(~(_ => mass),0n,holes,odd,tail)
      +left = Nat.mul(mass(even),Terminal.indicator(accept,Nat.is_eq(label,holes),odd,False{}))
      +right = Nat.mul(mass(uneven),Terminal.indicator(accept,Nat.is_eq(label,holes),odd,True{}))
      +tail_mass = Label.measure(~Terminal.Bin,~mass,~Terminal.score,query,key,tail)
      %Equal.sym(Nat,Nat.add(left,right),Bool.pick(Nat,accept,head,0n),
        picked_digits(~mass,accept,Nat.is_eq(label,holes),odd,even,uneven)) :
        {Nat.add(_,tail_mass) == Bool.pick(Nat,accept,Nat.add(head,rest),0n) : Nat}
      %Equal.sym(Nat,tail_mass,Bool.pick(Nat,accept,rest,0n),
        Laws.codec_roof_terminal_bin_observation(~mass,key,cap,border,holes,odd,tail)) :
        {Nat.add(Bool.pick(Nat,accept,head,0n),_) == Bool.pick(Nat,accept,Nat.add(head,rest),0n) : Nat}
      Equal.sym(Nat,Bool.pick(Nat,accept,Nat.add(head,rest),0n),
        Nat.add(Bool.pick(Nat,accept,head,0n),Bool.pick(Nat,accept,rest,0n)),
        WeightProof.gated_sum(accept,head,rest,Nat.add(head,rest),{==}))
