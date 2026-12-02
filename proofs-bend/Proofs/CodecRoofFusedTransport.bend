import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofFusedShift.bend as Fused
import ./CodecRoofFusedShiftLaws.bend as Laws
import ./CodecRoofLayer.bend as Layer

def transfer(~Check: @+index: Nat -> @-t: Merge.Target -> Data,+index: Nat,-target: Merge.Target,+view: Layer.TargetView,
  equal: {Layer.restore(view) == target : Merge.Target},known: Check(index,target)) -> Check(index,Layer.restore(view)):
  %Equal.sym(Merge.Target,Layer.restore(view),target,equal) : Check(index,_)
  known

def copied(~Check: @+index: Nat -> @-t: Merge.Target -> Data,~After: @+index: Nat -> @-m: Merge.Metered -> Data,
  +index: Nat,+ways: Nat,+step: Merge.ScanStep,+key: Merge.Key,+bins: +List<Weights.Bin>,+holes: Nat,+odd: Bool,+remaining: Nat,
  -target: Merge.Target,known: Check(index,target),
  certify: @aim: Merge.Target -> Check(index,aim) ->
    After(index,Merge.emit(~Weights.add,aim,step,key,Weights.scale_bins(~Digits.scale_weight,ways,bins),holes,odd,remaining)),
  copy: Layer.Snapshot(target)) -> After(index,Merge.emit_scaled(ways,target,step,key,bins,holes,odd,remaining)):
  (+view,+same) = copy
  %same : After(index,Merge.emit_scaled(ways,_,step,key,bins,holes,odd,remaining))
  %Laws.codec_roof_fused_emit_exact(ways,Layer.restore(view),step,key,bins,holes,odd,remaining) : After(index,_)
  certify(Layer.restore(view),transfer(~Check,index,target,view,same,known))

def check(~Check: @+index: Nat -> @-t: Merge.Target -> Data,~After: @+index: Nat -> @-m: Merge.Metered -> Data,
  +index: Nat,+ways: Nat,+step: Merge.ScanStep,+key: Merge.Key,+bins: +List<Weights.Bin>,+holes: Nat,+odd: Bool,+remaining: Nat,
  target: Merge.Target,known: Check(index,target),
  certify: @aim: Merge.Target -> Check(index,aim) ->
    After(index,Merge.emit(~Weights.add,aim,step,key,Weights.scale_bins(~Digits.scale_weight,ways,bins),holes,odd,remaining))) ->
  After(index,Merge.emit_scaled(ways,target,step,key,bins,holes,odd,remaining)):
  copied(~Check,~After,index,ways,step,key,bins,holes,odd,remaining,target,known,certify,Layer.snapshot(target))
