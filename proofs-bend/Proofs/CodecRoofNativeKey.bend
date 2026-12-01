import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./Arithmetic.bend as A
import ./CodecRoofSchedulerScore.bend as ScheduleProof
import ./CodecRoofSchedulerScoreLaws.bend as Schedule
import ./CodecRoofTermSelectLaws.bend as Sparse
import ./CodecRoofNativeKeyLaws.bend as Laws
import ./CodecRoofNativePrefix.bend as Prefix

def compiled_result(~mass: Digits.Number -> Nat,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  ~merge_sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Weights.native_add(0n,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +prefix: +List<Bool>,+depth: Nat,+allowance: Nat,+cap: Nat,+holes: Nat,+odd: Bool,+fuel: Nat,compiled: Frontier.Plan,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},
  geometric: {Nat.is_le(holes,70n) == True{} : Bool},capped: {Nat.is_le(holes,cap) == True{} : Bool},
  zero: {mass(Digits.NumberZero{}) == 0n : Nat},unit: {mass(Digits.single(1n)) == 1n : Nat}) ->
  Sparse.BinMass(~mass,holes,odd,Prefix.count(prefix,cap,holes,odd,compiled),
    Merge.begin(~Merge.scan_layer(~Weights.add,~Merge.key),~Merge.key,Upper.columns(Upper.masks(10n,prefix)),
      Merge.layout_limited(depth,allowance),cap,fuel,compiled)):
  Frontier.Plan{plans,border} = compiled
  Schedule.codec_roof_native_prefix_score(~mass,~Merge.key,~sum,~merge_sum,depth,allowance,cap,border,holes,odd,prefix,plans,fuel,scope,
    A.min_lower(holes,70n,cap,geometric,capped),zero,unit)

def Laws.codec_roof_native_key_exact(mass,sum,merge_sum,prefix,depth,allowance,cap,holes,odd,fuel,scope,geometric,capped,zero,unit):
  compiled_result(~mass,~sum,~merge_sum,prefix,depth,allowance,cap,holes,odd,fuel,Frontier.compile(),scope,geometric,capped,zero,unit)
