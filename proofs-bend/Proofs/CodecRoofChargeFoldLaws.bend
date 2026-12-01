import Base
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofStageScoreLaws.bend as Stage
import ./CodecRoofWeightedLaws.bend as Weight
import ./CodecRoofLabelScoreLaws.bend as Layer
import ./CodecRoofChoiceMassLaws.bend as Choice
import ./CodecRoofGroupsLaws.bend as Group

# 291. Exact multiplicities and continuation scores for grouped roof charges

# The observation includes the destination and the hole/parity shift, but
# the count of original bytes is independent of its value.
def charge_sum(~D: Data,~score: @+context: D -> Groups.Charge -> Nat,+context: D,groups: +List<Groups.Counted>) -> Nat:
  match groups:
    case Nil{}: 0n
    case Con{Groups.Counted{charge,ways},rest}:
      Nat.add(Nat.mul(ways,score(context,charge)),charge_sum(~D,~score,context,rest))

def original_charges(~D: Data,~score: @+context: D -> Groups.Charge -> Nat,+context: D,bytes: +List<Upper.Byte>) -> Nat:
  match bytes:
    case Nil{}: 0n
    case Con{head,rest}: Nat.add(score(context,Groups.charge(head)),original_charges(~D,~score,context,rest))

# Guarantees: each counted charge contributes exactly once per original byte, for any score of the charge.
# Why it matters: the relaxed scanner can multiply by the original multiplicity without changing the independent continuation count.
law codec_roof_counted_charges_exact:
  for ~D: Data
  for ~score: @+context: D -> Groups.Charge -> Nat
  for +context: D
  for +bytes: +List<Upper.Byte>
  {charge_sum(~D,~score,context,Groups.count_charges(bytes)) == original_charges(~D,~score,context,bytes) : Nat}

def one(+context: Unit,_: Groups.Charge) -> Nat:
  1n

# Guarantees: counting one unit for each occurrence yields exactly the raw byte count.
# Why it matters: a complete charged scan has the same logical fuel charge as the plain byte scan.
law codec_roof_counted_charge_units:
  for +bytes: +List<Upper.Byte>
  {charge_sum(~Unit,~one,Unit{},Groups.count_charges(bytes)) == List.length(&2,Upper.Byte,bytes) : Nat}

type ChargeFold<-C: Data> is Data:
  Fold{source: Choice.Source<C>, column: U32, holes: Nat, odd: Bool, blocked: Bool}

def observe_charge(~C: Data,~score: Layer.Score(~C),+input: ChargeFold<C>,charge: Groups.Charge) -> Nat:
  match input charge:
    case Fold{_,_,_,_,True{}} _: 0n
    case Fold{Choice.Source{context,cap,cursor,_},column,holes,odd,False{}} Groups.Charge{ceiling,cost,flip}:
      Weight.prior_score(~Layer.AtKey<C>,~Layer.at_key(~C,~score),cost,flip,cap,
        Layer.AtKey{context,Merge.relaxed_step(cursor,column,ceiling)},holes,odd)

def observe_byte(~C: Data,~score: Layer.Score(~C),+input: ChargeFold<C>,+column: U32,+byte: Upper.Byte) -> Nat:
  Fold{source,_,holes,odd,blocked} = input
  Stage.gate(~C,~score,~Merge.relaxed_key,blocked,column,byte,source,holes,odd)

# Guarantees: the grouped charge fold has exactly the same continuation score as the original byte fold.
# Why it matters: the comparison uses the actual relaxed transition and source label, including the placement gate and hole cap.
law codec_roof_relaxed_counted_score:
  for ~C: Data
  for ~score: Layer.Score(~C)
  for +source: Choice.Source<C>
  for +column: U32
  for +holes: Nat
  for +odd: Bool
  for +bytes: +List<Upper.Byte>
  {charge_sum(~ChargeFold<C>,~observe_charge(~C,~score),Fold{source,column,holes,odd,Choice.blocked(~C,source,column)},
      Groups.count_charges(bytes)) ==
    Group.byte_sum(~ChargeFold<C>,~observe_byte(~C,~score),Fold{source,column,holes,odd,Choice.blocked(~C,source,column)},column,bytes) : Nat}
