import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Range
import ./CodecRoofCorrectionLaws.bend as Correction
import ./CodecRoofMaskedCanonical.bend as Canonical
import ./CodecRoofRangeConfiguredLaws.bend as Laws
import ./CodecRoofRangeCorrection.bend as ReferenceProof
import ./CodecRoofRangeCorrectionLaws.bend as Reference
import ./CodecRoofRangeLeaf.bend as LeafProof
import ./CodecRoofRangeLeafLaws.bend as Leaf
import ./CodecRoofRangeModel.bend as Model
import ./CodecRoofRecursiveCorrectionLaws.bend as Recursive
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row

def leaf(~prefix: +List<Bool>,~cap: Nat,~fuel: Nat,~column: Nat,~limit: Nat,
  +ones: U32,+zeros: U32,+fixed: Nat) ->
  Correction.Sound(1n+Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota()),
    Row.model(~Range.Query,~Reference.items,Model.context(prefix,cap,fuel,column,limit),0n,ones,zeros),
    Range.measure(Model.context(prefix,cap,fuel,column,limit),Bound.Restriction{ones,zeros},Bound.depth_for(fixed))):
  %Recursive.codec_roof_correction_radix(Digits.upper_quota(),Digits.lower_quota()) :
    Correction.Sound(_,Row.model(~Range.Query,~Reference.items,Model.context(prefix,cap,fuel,column,limit),0n,ones,zeros),
      Range.measure(Model.context(prefix,cap,fuel,column,limit),Bound.Restriction{ones,zeros},Bound.depth_for(fixed)))
  Leaf.codec_roof_range_leaf_canonical(~prefix,~cap,~fuel,~column,~limit,~ones,~zeros,~Bound.depth_for(fixed),~Canonical.depth_bound(fixed))

def config(+prefix: +List<Bool>,+cap: Nat,+column: Nat,
  inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool},
  selected: {Nat.is_lt(column,10n) == True{} : Bool}) ->
  {Some{cap} == Bound.charged_config(Relaxed.full_height(cap),Bool.and(Nat.is_le(List.length(&2,Bool,prefix),200n),Nat.is_lt(column,10n))) : Maybe<&2,Nat>}:
  %Equal.sym(Bool,Nat.is_le(List.length(&2,Bool,prefix),200n),True{},inside) :
    {Some{cap} == Bound.charged_config(Relaxed.full_height(cap),Bool.and(_,Nat.is_lt(column,10n))) : Maybe<&2,Nat>}
  %Equal.sym(Bool,Nat.is_lt(column,10n),True{},selected) :
    {Some{cap} == Bound.charged_config(Relaxed.full_height(cap),Bool.and(True{},_)) : Maybe<&2,Nat>}
  {==}

def count_call(+base: Nat,+prefix: +List<Bool>,+cap: Nat,+fuel: Nat,+column: Nat,+limit: Nat) ->
  {Bound.correct_rows(~Range.Query,~Range.measure,Model.context(prefix,cap,fuel,column,limit),base,7n,
      Reference.known(Model.context(prefix,cap,fuel,column,limit)),0,0,0n) ==
    Range.count_config(base,Some{cap},prefix,column,limit,fuel) : Upper.Receipt}:
  {==}

def move_base(+from: Nat,+to: Nat,+value: Nat,-run: Nat -> Upper.Receipt,
  same: {from == to : Nat},proof: Correction.Sound(from,value,run(from))) -> Correction.Sound(to,value,run(to)):
  %same : Correction.Sound(_,value,run(_))
  proof

def Laws.codec_roof_range_configured_count(prefix,cap,fuel,column,limit,inside,selected):
  +query = Model.context(prefix,cap,fuel,column,limit)
  +value = Row.model(~Range.Query,~Reference.items,query,7n,0,0)
  +size = Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota())
  +base = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  %config(prefix,cap,column,inside,selected) :
    Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
      Row.model(~Range.Query,~Reference.items,Model.context(prefix,cap,fuel,column,limit),7n,0,0),
      Range.count_config(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),_,prefix,column,limit,fuel))
  %count_call(base,prefix,cap,fuel,column,limit) :
    Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
      Row.model(~Range.Query,~Reference.items,Model.context(prefix,cap,fuel,column,limit),7n,0,0),_)
  move_base(1n+size,base,value,_base => Bound.correct_rows(~Range.Query,~Range.measure,query,_base,7n,Reference.known(query),0,0,0n),
    Equal.sym(Nat,base,1n+size,Recursive.codec_roof_correction_radix(Digits.upper_quota(),Digits.lower_quota())),
    Reference.codec_roof_range_correction_sound(~size,~query,~(+ones => +zeros => +fixed => leaf(~prefix,~cap,~fuel,~column,~limit,ones,zeros,fixed)),
      7n,0,0,0n,{==},{==}))
