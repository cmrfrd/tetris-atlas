import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecPacked.bend as Pack
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./CodecRoofLayerSupportLaws.bend as S
import ./CodecRoofScanSupportLaws.bend as Scan
import ./CodecRoofScheduleBytesLaws.bend as Bytes

# 135. Geometric support through the production roof scheduler

def terminal_target(cap: Nat) -> Merge.Target:
  Merge.Last{Array.new(Digits.Number,Pack.slot_depth(Upper.spectrum_slots(cap)),Digits.NumberZero{})}

def StageGuard() -> Type:
  @+index: Nat -> @+stages: +List<Upper.Stage> -> Data

def FinalChecked(~P: S.BinCheck(),~Witness: @+index: Nat -> Data,~Guard: StageGuard(),~project: Upper.Cursor -> Merge.Key,~Claim: @+index: Nat -> Merge.Spectrum -> Type,
  +depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border) -> Type:
  @+index: Nat -> @+witness: Witness(index) -> @+options: +List<Upper.Byte> -> @+shapes: +List<Game.Shape> ->
  @source: Merge.Layer -> @+fuel: Nat -> @+peak: Merge.Sizes ->
  {Upper.bytes_bounded(options) == True{} : Bool} ->
  Guard(index,[Upper.Stage{options,shapes}]) ->
  S.LayerChecked(~P,index,source) ->
  Claim(index,Merge.finish(Merge.scan_layer(~Weights.add,~project,Merge.layout_limited(depth,allowance),
    options,shapes,cap,border,source,fuel,terminal_target(cap)),cap,peak))

def FinalStep(~project: Upper.Cursor -> Merge.Key,~Claim: Merge.Spectrum -> Data,
  +depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border) -> Type:
  @+limit: Nat -> @+options: +List<Upper.Byte> -> @+shapes: +List<Game.Shape> ->
  @source: Merge.Layer -> @+fuel: Nat -> @+peak: Merge.Sizes ->
  {Upper.bytes_bounded(options) == True{} : Bool} ->
  {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool} ->
  S.LayerSupport(limit,source) ->
  Claim(Merge.finish(Merge.scan_layer(~Weights.add,~project,Merge.layout_limited(depth,allowance),
    options,shapes,cap,border,source,fuel,terminal_target(cap)),cap,peak))

# Guarantees: the actual scheduler preserves a coefficient invariant from its supplied source layer to the terminal readout.
# Why it matters: intermediate and terminal scans share the same induction for hole bounds and normalized coefficients.
law codec_roof_schedule_checked:
  for ~step_index: Nat -> Nat
  for ~Witness: @+index: Nat -> Data
  for ~Guard: StageGuard()
  for ~P: S.BinCheck()
  for ~Q: S.HistogramCheck()
  for ~project: Upper.Cursor -> Merge.Key
  for ~Claim: @+index: Nat -> Merge.Spectrum -> Type
  for ~advance: Scan.Advance(~step_index,~Witness,~P,~Q,~Weights.add,~project)
  for ~move_witness: @+index: Nat -> Witness(index) -> Witness(step_index(index))
  for ~after_guard: @+index: Nat -> @+stage: Upper.Stage -> @+rest: +List<Upper.Stage> ->
    Guard(index,Con{stage,rest}) -> Guard(step_index(index),rest)
  for ~carry_claim: @+index: Nat -> @-result: Merge.Spectrum -> Claim(step_index(index),result) -> Claim(index,result)
  for ~cutoff: @+index: Nat -> @remaining: Nat -> @width: Merge.Sizes -> Claim(index,Merge.Cutoff{remaining,width})
  for +schedule: +List<Upper.Stage>
  for +depth: Nat
  for +allowance: Nat
  for +cap: Nat
  for +border: Frontier.Border
  for +index: Nat
  for +witness: Witness(index)
  for source: Merge.Layer
  for +fuel: Nat
  for +peak: Merge.Sizes
  for +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  for +bounded: Bytes.StageFit(schedule)
  for +fits: Guard(index,schedule)
  for prior: S.LayerChecked(~P,index,source)
  for final: FinalChecked(~P,~Witness,~Guard,~project,~Claim,depth,allowance,cap,border)
  Claim(index,Merge.layers(~Merge.scan_layer(~Weights.add,~project),schedule,Merge.layout_limited(depth,allowance),cap,border,source,fuel,peak))

# Guarantees: the actual prefix scheduler reaches its terminal stage with bounded spectrum labels and a total geometric charge at most 70.
# Why it matters: a proof for bounded terminal transfers now lifts through the actual initialized run and all cutoffs.
law codec_roof_prefix_scheduler_support:
  for ~project: Upper.Cursor -> Merge.Key
  for ~Claim: Merge.Spectrum -> Data
  for ~cutoff: @remaining: Nat -> @width: Merge.Sizes -> Claim(Merge.Cutoff{remaining,width})
  for +prefix: +List<Bool>
  for +depth: Nat
  for +allowance: Nat
  for +cap: Nat
  for +border: Frontier.Border
  for +plans: +List<+List<Game.Shape>>
  for +fuel: Nat
  for depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  for final: FinalStep(~project,~Claim,depth,allowance,cap,border)
  Claim(Merge.begin(~Merge.scan_layer(~Weights.add,~project),~project,Upper.columns(Upper.masks(10n,prefix)),
    Merge.layout_limited(depth,allowance),cap,fuel,Frontier.Plan{plans,border}))
