import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofInsertMass.bend as Proof
import ./CodecRoofInsertMassLaws.bend as Mass
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofAdvanceMassLaws.bend as Laws

def zero_amount(pick: Bool) -> {Bool.pick(Nat,pick,0n,0n) == 0n : Nat}:
  match pick:
    case False{}: {==}
    case True{}: {==}

def empty_selected(~mass: Digits.Number -> Nat,+label: Mass.Label,+key: Merge.Key) ->
  {Mass.selected(~mass,label,key,[]) == 0n : Nat}:
  Mass.Label{wanted,_,_} = label
  zero_amount(Merge.same(wanted,key))

def Laws.codec_roof_advance_adds_mass(each,mass,project,base,sum,wanted,holes,odd,depth,allowance,cap,shapes,border,cursor,column,byte,bins,layer,fuel,scope):
  Observe.codec_roof_advance_adds_observation(~Mass.Label,~(a => b => Weights.merge_with(~each,a,b,base)),~Mass.selected(~mass),
    ~Proof.selected_join(~each,~mass,~base,~sum),~empty_selected(~mass),~project,Mass.Label{wanted,holes,odd},
    depth,allowance,cap,shapes,border,cursor,column,byte,bins,layer,fuel,scope)

def Laws.codec_roof_fresh_mass_zero(mass,wanted,holes,odd,plan):
  Observe.codec_roof_fresh_observation_zero(~Mass.Label,~Mass.selected(~mass),Mass.Label{wanted,holes,odd},plan)

def Laws.codec_roof_seed_adds_mass(mass,wanted,seed,holes,odd,plan):
  Observe.codec_roof_seed_observation_exact(~Mass.Label,~Mass.selected(~mass),Mass.Label{wanted,holes,odd},seed,plan)
