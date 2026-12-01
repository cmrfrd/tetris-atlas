import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofBackwardModel.bend as Model
import ./CodecRoofChargeReceiptLaws.bend as Laws
import ./CodecRoofChargeReferenceLaws.bend as Ref
import ./CodecRoofChargeSchedule.bend as SchedulerProof
import ./CodecRoofChargeScheduleLaws.bend as Scheduler
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofPrefixConsistencyLaws.bend as Prefix
import ./CodecRoofPrefixConsistency.bend as LimitsProof
import ./CodecRoofWeightedPolynomialLaws.bend as Native
import ./CodecRoofRelaxedBins.bend as BinProof
import ./CodecRoofRelaxedBinsLaws.bend as Bins
import ./CodecRoofRelaxedReceipt.bend as ReceiptProof
import ./CodecRoofRelaxedReceiptLaws.bend as Receipt
import ./CodecRoofRelaxedWeightLaws.bend as Weight
import ./CodecRoofRepresentativeLaws.bend as Rep
import ./CodecRoofSparseWeightLaws.bend as Sparse
import ./CodecRoofSpectrumShapeLaws.bend as Shape
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofTermSelectLaws.bend as Term
import ./CodecRoofTermsLaws.bend as Terms

def physical_bin(~mass: Digits.Number -> Nat,~scale: Ref.ExactScale(~mass),
  ~add: Laws.Add(~mass,~Digits.add),~merge: Laws.Add(~mass,~Weights.native_add(0n)),
  ~zero: {mass(Digits.NumberZero{}) == 0n : Nat},~one: {mass(Digits.single(1n)) == 1n : Nat},
  ~fixed: +List<Count.Fixed>,~ones: U32,~zeros: U32,~plans: +List<+List<Game.Shape>>,
  ~border: Frontier.Border,~cap: Nat,~depth: Nat,~allowance: Nat,~fuel: Nat,
  ~ready: Bins.Certified(border,Receipt.schedule(fixed,ones,zeros,plans)),
  ~width: {Nat.is_le(List.length(&2,Count.Fixed,fixed),10n) == True{} : Bool},
  ~scope: {Nat.is_le(depth,31n) == True{} : Bool},
  +holes: Nat,+odd: Bool,+within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool}) ->
  Term.BinMass(~mass,holes,odd,Bins.physical(Bin.Bin{cap,border,holes,odd},Receipt.schedule(fixed,ones,zeros,plans)),
    Receipt.spectrum_with(~Merge.scan_charged,fixed,ones,zeros,depth,allowance,cap,fuel,Frontier.Plan{plans,border})):
  +schedule = Receipt.schedule(fixed,ones,zeros,plans)
  +bin : Bin.Bin = Bin.Bin{cap,border,holes,odd}
  +count = Model.fixed_score(~Merge.relaxed_key,~Groups.representative,schedule)(bin,Merge.relaxed_key(Upper.initial()),0n,False{})
  +spectrum = Receipt.spectrum_with(~Merge.scan_charged,fixed,ones,zeros,depth,allowance,cap,fuel,Frontier.Plan{plans,border})
  BinProof.bin_transport(~mass,holes,odd,count,Bins.physical(bin,schedule),spectrum,
    Bins.codec_roof_relaxed_bin_words(schedule,bin,ready),
    Scheduler.codec_roof_charged_masked_score(~mass,~scale,~add,~merge,
      depth,allowance,cap,border,holes,odd,fixed,ones,zeros,plans,fuel,width,scope,within,zero,one))

def weighted_total(~mass: Digits.Number -> Nat,~scale: Ref.ExactScale(~mass),
  ~add: Laws.Add(~mass,~Digits.add),~merge: Laws.Add(~mass,~Weights.native_add(0n)),
  ~zero: {mass(Digits.NumberZero{}) == 0n : Nat},~one: {mass(Digits.single(1n)) == 1n : Nat},
  ~fixed: +List<Count.Fixed>,~ones: U32,~zeros: U32,~plans: +List<+List<Game.Shape>>,
  ~border: Frontier.Border,~cap: Nat,~depth: Nat,~allowance: Nat,~fuel: Nat,~model: Polynomial.Polynomial,
  ~ready: Bins.Certified(border,Receipt.schedule(fixed,ones,zeros,plans)),
  ~width: {Nat.is_le(List.length(&2,Count.Fixed,fixed),10n) == True{} : Bool},
  ~scope: {Nat.is_le(depth,31n) == True{} : Bool}) ->
  Receipt.Total(~mass,model,cap,Receipt.population(model,cap,border,Receipt.schedule(fixed,ones,zeros,plans)),
    Receipt.spectrum_with(~Merge.scan_charged,fixed,ones,zeros,depth,allowance,cap,fuel,Frontier.Plan{plans,border})):
  +plan : Frontier.Plan = Frontier.Plan{plans,border}
  +stages = Receipt.schedule(fixed,ones,zeros,plans)
  +spectrum = Receipt.spectrum_with(~Merge.scan_charged,fixed,ones,zeros,depth,allowance,cap,fuel,plan)
  ReceiptProof.physical_total(~mass,model,cap,border,stages,spectrum,
    Sparse.codec_roof_sparse_weighted_readout(~Weight.Input,~mass,~Weight.bins,~ReceiptProof.inputs(model,cap,border,stages),
      ~spectrum,~physical_bin(~mass,~scale,~add,~merge,~zero,~one,~fixed,~ones,~zeros,~plans,~border,~cap,~depth,~allowance,~fuel,~ready,~width,~scope),
      zero,spectrum,{==},Shape.codec_roof_scheduler_spectrum_shape(~Merge.scan_charged,~Merge.relaxed_key,
        Bound.columns(fixed,ones,zeros),Merge.layout_limited(depth,allowance),cap,fuel,plan)),
    Weight.codec_roof_relaxed_masked_weighted_bins(fixed,ones,zeros,plans,model,cap,border,width))

def prepared_measure_with(~scan: Merge.StageScan(),+prefix: +List<Bool>,+ones: U32,+zeros: U32,+cap: Nat,+depth: Nat,+fuel: Nat,
  legal: {Receipt.allows(prefix,ones,zeros) == True{} : Bool}) ->
  {Receipt.prepared_report_with(~scan,prefix,ones,zeros,depth,2097152n,cap,fuel,Frontier.compile()) ==
    Bound.measure_with(~scan,Prefix.key(cap),Upper.masks(10n,prefix),Bound.Restriction{ones,zeros},depth,cap,fuel) : Merge.Report}:
  +fixed = Upper.masks(10n,prefix)
  +key = Prefix.key(cap)
  +options = Bound.columns(fixed,ones,zeros)
  +layout = Merge.layout_limited(depth,2097152n)
  +report = Receipt.prepared_report_with(~scan,prefix,ones,zeros,depth,2097152n,cap,fuel,Frontier.compile())
  +query = Merge.query_with(~scan,~Merge.relaxed_key,Band.build(key,12n,fixed),options,layout,cap,fuel)
  Equal.trans(Merge.Report,report,query,Bound.measure_with(~scan,key,fixed,Bound.Restriction{ones,zeros},depth,cap,fuel),
    Equal.cong(Maybe<&1,Band.Cache>,Merge.Report,cache => Merge.query_with(~scan,~Merge.relaxed_key,cache,options,layout,cap,fuel),
      Some{Native.prepared(12n,10n,cap,fixed)},Band.build(key,12n,fixed),
      Equal.sym(Maybe<&1,Band.Cache>,Band.build(key,12n,fixed),Some{Native.prepared(12n,10n,cap,fixed)},LimitsProof.prepared_cache(prefix,cap))),
    Equal.cong(Bool,Merge.Report,ok => Bound.scan_with(~scan,ok,key,fixed,options,depth,cap,fuel),
      True{},Receipt.allows(prefix,ones,zeros),Equal.sym(Bool,Receipt.allows(prefix,ones,zeros),True{},legal)))

def Laws.codec_roof_charged_masked_measure(mass,scale,add,merge,deposit,combine,zero,one,prefix,ones,zeros,cap,depth,fuel,scope,legal):
  +fixed = Upper.masks(10n,prefix)
  +plan = Frontier.compile()
  +plans = Rep.checks(plan)
  +border = Rep.border(plan)
  +model = Assembly.assembled_model(12n,10n,fixed)
  +expected = Receipt.population(model,cap,border,Receipt.schedule(fixed,ones,zeros,plans))
  +spectrum = Receipt.spectrum_with(~Merge.scan_charged,fixed,ones,zeros,depth,2097152n,cap,fuel,plan)
  +prepared = Receipt.prepared_report_with(~Merge.scan_charged,prefix,ones,zeros,depth,2097152n,cap,fuel,plan)
  +actual = Bound.measure_with(~Merge.scan_charged,Prefix.key(cap),fixed,Bound.Restriction{ones,zeros},depth,cap,fuel)
  ReceiptProof.carry_counted(~mass,expected,fuel,spectrum,prepared,actual,
    prepared_measure_with(~Merge.scan_charged,prefix,ones,zeros,cap,depth,fuel,legal),
    ReceiptProof.joined(~mass,model,cap,expected,fuel,spectrum,prepared,
      weighted_total(~mass,~scale,~add,~merge,~zero,~one,~fixed,~ones,~zeros,~plans,~border,~cap,~depth,~2097152n,~fuel,~model,
        ~Bins.codec_roof_relaxed_compiled_geometry(Bound.columns(fixed,ones,zeros),Game.pieces()),~ReceiptProof.width_ok(prefix),~scope),
      Budget.codec_roof_join_assembly_budget_receipt(~mass,~add,~scale,~deposit,~combine,
        12n,10n,cap,fixed,spectrum,fuel,{==},{==},{==},Prefix.codec_roof_prefix_valid_physical_rows(10n,prefix,12n,{==}),zero,one)))
