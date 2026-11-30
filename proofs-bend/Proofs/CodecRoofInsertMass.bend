import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofWeights.bend as WeightProof
import ./CodecRoofWeightsLaws.bend as Weight
import ./CodecRoofLayerObservation.bend as ObserveProof
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofInsertMassLaws.bend as Laws

def selected_join(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~base: Nat,~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +label: Laws.Label,+key: Merge.Key,+old: +List<Weights.Bin>,+incoming: +List<Weights.Bin>) ->
  {Laws.selected(~mass,label,key,Weights.merge_with(~each,old,incoming,base)) ==
    Nat.add(Laws.selected(~mass,label,key,old),Laws.selected(~mass,label,key,incoming)) : Nat}:
  Laws.Label{+wanted,+holes,+odd} = label
  +merged = Weights.merge_with(~each,old,incoming,base)
  +left = Weight.total_mass(~(_ => mass),0n,holes,odd,old)
  +right = Weight.total_mass(~(_ => mass),0n,holes,odd,incoming)
  +joined = Weight.total_mass(~(_ => mass),0n,holes,odd,merged)
  +same = Weight.codec_roof_weights_mass_congr(~(_ => mass),~(_ => mass),~0n,~base,~(_ => {==}),holes,odd,merged)
  +old_same = Weight.codec_roof_weights_mass_congr(~(_ => mass),~(_ => mass),~base,~0n,~(_ => {==}),holes,odd,old)
  +incoming_same = Weight.codec_roof_weights_mass_congr(~(_ => mass),~(_ => mass),~base,~0n,~(_ => {==}),holes,odd,incoming)
  +mid = Weight.total_mass(~(_ => mass),base,holes,odd,merged)
  +old_at_base = Weight.total_mass(~(_ => mass),base,holes,odd,old)
  +incoming_at_base = Weight.total_mass(~(_ => mass),base,holes,odd,incoming)
  WeightProof.gated_sum(Merge.same(wanted,key),left,right,joined,
    Equal.trans(Nat,joined,mid,Nat.add(left,right),same,
      Equal.trans(Nat,mid,Nat.add(old_at_base,incoming_at_base),Nat.add(left,right),
        Weight.codec_roof_weights_merge_mass(~Nat,~each,~(_ => mass),~(_ => base),~(_ => sum),0n,holes,odd,old,incoming),
        Equal.trans(Nat,Nat.add(old_at_base,incoming_at_base),Nat.add(left,incoming_at_base),Nat.add(left,right),
          Equal.cong(Nat,Nat,n => Nat.add(n,incoming_at_base),old_at_base,left,old_same),
          Equal.cong(Nat,Nat,n => Nat.add(left,n),incoming_at_base,right,incoming_same)))))

def Laws.codec_roof_insert_adds_mass(each,mass,base,sum,wanted,key,holes,odd,depth,incoming,left,at,allowance,before,sizes,span,fits,scope):
  Observe.codec_roof_insert_adds_observation(~Laws.Label,~(a => b => Weights.merge_with(~each,a,b,base)),~Laws.selected(~mass),
    ~selected_join(~each,~mass,~base,~sum),Laws.Label{wanted,holes,odd},key,depth,incoming,left,at,allowance,before,sizes,span,fits,scope)
