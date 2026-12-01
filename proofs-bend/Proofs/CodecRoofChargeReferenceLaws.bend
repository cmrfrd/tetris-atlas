import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofChargeExpandLaws.bend as Expand
import ./CodecRoofGroupMassLaws.bend as Plain
import ./CodecRoofLabelScoreLaws.bend as Label

# 295. Agreement of counted roof options with the original bytes

def ExactScale(~mass: Digits.Number -> Nat) -> Type:
  @+ways: Nat -> @+value: Digits.Number ->
    {mass(Digits.scale_weight(ways,value)) == Nat.mul(ways,mass(value)) : Nat}

def plain_amount(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),+context: C,pass: Expand.Pass,
  +source: Upper.Cursor,+bins: +List<Weights.Bin>,options: +List<Groups.Choice>) -> Nat:
  Expand.Pass{_,_,cap,shapes,_} = pass
  Plain.observed_groups(~C,~Label.measure(~C,~mass,~score),~Merge.relaxed_key,context,cap,source,shapes,options,bins)

# Guarantees: preparing counted charges preserves the guarded original-byte sum for every source and weighted observation.
# Why it matters: the accelerated choice loop adds the same mathematical count as the already checked reference.
law codec_roof_charged_options_exact:
  for ~C: Data
  for ~mass: Digits.Number -> Nat
  for ~score: Label.Score(~C)
  for ~scales: ExactScale(~mass)
  for +context: C
  for +pass: Expand.Pass
  for +source: Upper.Cursor
  for +bins: +List<Weights.Bin>
  for +options: +List<Groups.Choice>
  {Expand.groups_amount(~C,~Label.measure(~C,~mass,~score),context,pass,source,bins,Groups.charged_choices(options)) ==
    plain_amount(~C,~mass,~score,context,pass,source,bins,options) : Nat}
