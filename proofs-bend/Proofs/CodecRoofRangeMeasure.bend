import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Range
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofBackwardModel.bend as Model
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofChargeLimitLaws.bend as Limit
import ./CodecRoofChargeReferenceLaws.bend as Ref
import ./CodecRoofChargeSchedule.bend as SchedulerProof
import ./CodecRoofJointBudget.bend as BudgetProof
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofPrefixConsistency.bend as PrefixProof
import ./CodecRoofPrefixConsistencyLaws.bend as Prefix
import ./CodecRoofRangeMasks.bend as MasksProof
import ./CodecRoofRangeMasksLaws.bend as Masks
import ./CodecRoofRangeMeasureLaws.bend as Laws
import ./CodecRoofRangeModel.bend as RangeModel
import ./CodecRoofRelaxedBins.bend as BinProof
import ./CodecRoofRelaxedBinsLaws.bend as Bins
import ./CodecRoofRelaxedReceipt.bend as ReceiptProof
import ./CodecRoofRelaxedReceiptLaws.bend as Receipt
import ./CodecRoofRelaxedWeight.bend as WeightProof
import ./CodecRoofRelaxedWeightLaws.bend as Weight
import ./CodecRoofRepresentativeLaws.bend as Rep
import ./CodecRoofSparseWeight.bend as SparseProof
import ./CodecRoofSparseWeightLaws.bend as Sparse
import ./CodecRoofSpectrumShape.bend as ShapeProof
import ./CodecRoofSpectrumShapeLaws.bend as Shape
import ./CodecRoofStageBudget.bend as Bounds
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofTermSelectLaws.bend as Term
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofWeightedPolynomialLaws.bend as Native

def fit(-stages: +List<Upper.Stage>,bounds: Bounds.Fits(0n,stages) & (Bounds.StageFit(stages) &
  Limit.StagesFit(240n,stages))) -> Bounds.Fits(0n,stages):
  (budget,_) = bounds
  budget

def byte_fit(-stages: +List<Upper.Stage>,bounds: Bounds.Fits(0n,stages) & (Bounds.StageFit(stages) &
  Limit.StagesFit(240n,stages))) -> Bounds.StageFit(stages):
  (_, (bytes,_)) = bounds
  bytes

def bin_weight(~mass: Digits.Number -> Nat,~scale: Ref.ExactScale(~mass),
  ~add: Scatter.Additive(~mass,~Digits.add),~merge: Scatter.Additive(~mass,~Weights.native_add(0n)),
  ~zero: {mass(Digits.NumberZero{}) == 0n : Nat},~one: {mass(Digits.single(1n)) == 1n : Nat},
  ~prefix: +List<Bool>,~ones: U32,~zeros: U32,~column: Nat,~limit: Nat,~cap: Nat,~depth: Nat,~fuel: Nat,
  ~scope: {Nat.is_le(depth,31n) == True{} : Bool},+holes: Nat,+odd: Bool,
  +within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool}) ->
  Term.BinMass(~mass,holes,odd,Bins.physical(Bin.Bin{cap,Rep.border(Frontier.compile()),holes,odd},
    Upper.stages(RangeModel.options(prefix,ones,zeros,column,limit),Rep.checks(Frontier.compile()))),
    RangeModel.spectrum(RangeModel.options(prefix,ones,zeros,column,limit),depth,cap,fuel)):
  +options = RangeModel.options(prefix,ones,zeros,column,limit)
  +plans = Rep.checks(Frontier.compile())
  +border = Rep.border(Frontier.compile())
  +stages = Upper.stages(options,plans)
  +bin : Bin.Bin = Bin.Bin{cap,border,holes,odd}
  +score = Model.fixed_score(~Merge.relaxed_key,~Groups.representative,stages)(bin,Merge.relaxed_key(Upper.initial()),0n,False{})
  BinProof.bin_transport(~mass,holes,odd,score,Bins.physical(bin,stages),RangeModel.spectrum(options,depth,cap,fuel),
    Bins.codec_roof_relaxed_bin_words(stages,bin,Bins.codec_roof_relaxed_compiled_geometry(options,Game.pieces())),
    SchedulerProof.seeded_score(~mass,~scale,~add,~merge,depth,2097152n,cap,border,holes,odd,options,plans,fuel,scope,within,
      byte_fit(stages,Masks.codec_roof_range_scheduler_bounds(prefix,ones,zeros,column,limit,plans)),fit(stages,Masks.codec_roof_range_scheduler_bounds(prefix,ones,zeros,column,limit,plans)),zero,one))

def weighted_total(~mass: Digits.Number -> Nat,~scale: Ref.ExactScale(~mass),
  ~add: Scatter.Additive(~mass,~Digits.add),~merge: Scatter.Additive(~mass,~Weights.native_add(0n)),
  ~zero: {mass(Digits.NumberZero{}) == 0n : Nat},~one: {mass(Digits.single(1n)) == 1n : Nat},
  ~prefix: +List<Bool>,~ones: U32,~zeros: U32,~column: Nat,~limit: Nat,~cap: Nat,~depth: Nat,~fuel: Nat,
  ~scope: {Nat.is_le(depth,31n) == True{} : Bool}) ->
  Receipt.Total(~mass,Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),cap,
    RangeModel.physical(prefix,cap,RangeModel.options(prefix,ones,zeros,column,limit)),RangeModel.spectrum(RangeModel.options(prefix,ones,zeros,column,limit),depth,cap,fuel)):
  +options = RangeModel.options(prefix,ones,zeros,column,limit)
  +plans = Rep.checks(Frontier.compile())
  +border = Rep.border(Frontier.compile())
  +stages = Upper.stages(options,plans)
  +model = Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix))
  +spectrum = RangeModel.spectrum(options,depth,cap,fuel)
  ReceiptProof.physical_total(~mass,model,cap,border,stages,spectrum,
    Sparse.codec_roof_sparse_weighted_readout(~Weight.Input,~mass,~Weight.bins,~ReceiptProof.inputs(model,cap,border,stages),
      ~spectrum,~bin_weight(~mass,~scale,~add,~merge,~zero,~one,~prefix,~ones,~zeros,~column,~limit,~cap,~depth,~fuel,~scope),
      zero,spectrum,{==},Shape.codec_roof_scheduler_spectrum_shape(~Merge.scan_charged,~Merge.relaxed_key,
        options,Merge.layout_limited(depth,2097152n),cap,fuel,Frontier.compile())),
    Weight.codec_roof_relaxed_weighted_bins(stages,model,cap,border,fit(stages,Masks.codec_roof_range_scheduler_bounds(prefix,ones,zeros,column,limit,plans)),byte_fit(stages,Masks.codec_roof_range_scheduler_bounds(prefix,ones,zeros,column,limit,plans))))

def prepared(+prefix: +List<Bool>,+cap: Nat,+fuel: Nat,+depth: Nat,+options: +List<+List<Upper.Byte>>,
  legal: {Masks.available(options) == True{} : Bool}) ->
  {Merge.join_count(RangeModel.spectrum(options,depth,cap,fuel),Native.prepared(12n,10n,cap,Upper.masks(10n,prefix)),fuel) ==
    Bound.scan_with(~Merge.scan_charged,Masks.available(options),Prefix.key(cap),Upper.masks(10n,prefix),options,depth,cap,fuel) : Merge.Report}:
  +fixed = Upper.masks(10n,prefix)
  +key = Prefix.key(cap)
  +layout = Merge.layout_limited(depth,2097152n)
  +spectrum = RangeModel.spectrum(options,depth,cap,fuel)
  +query = Merge.query_with(~Merge.scan_charged,~Merge.relaxed_key,Band.build(key,12n,fixed),options,layout,cap,fuel)
  Equal.trans(Merge.Report,Merge.join_count(spectrum,Native.prepared(12n,10n,cap,fixed),fuel),query,
    Bound.scan_with(~Merge.scan_charged,Masks.available(options),key,fixed,options,depth,cap,fuel),
    Equal.cong(Maybe<&1,Band.Cache>,Merge.Report,table => Merge.query_with(~Merge.scan_charged,~Merge.relaxed_key,table,options,layout,cap,fuel),
      Some{Native.prepared(12n,10n,cap,fixed)},Band.build(key,12n,fixed),
      Equal.sym(Maybe<&1,Band.Cache>,Band.build(key,12n,fixed),Some{Native.prepared(12n,10n,cap,fixed)},PrefixProof.prepared_cache(prefix,cap))),
    Equal.cong(Bool,Merge.Report,enabled => Bound.scan_with(~Merge.scan_charged,enabled,key,fixed,options,depth,cap,fuel),
      True{},Masks.available(options),Equal.sym(Bool,Masks.available(options),True{},legal)))

def Laws.codec_roof_range_measure_value(mass,scale,add,merge,deposit,combine,zero,one,prefix,ones,zeros,column,limit,cap,depth,fuel,scope,legal):
  +fixed = Upper.masks(10n,prefix)
  +options = RangeModel.options(prefix,ones,zeros,column,limit)
  +spectrum = RangeModel.spectrum(options,depth,cap,fuel)
  +expected = RangeModel.physical(prefix,cap,options)
  +before = Merge.join_count(spectrum,Native.prepared(12n,10n,cap,fixed),fuel)
  +after = Bound.scan_with(~Merge.scan_charged,Masks.available(options),Prefix.key(cap),fixed,options,depth,cap,fuel)
  BudgetProof.counted(~mass,expected,fuel,spectrum,after,
    ReceiptProof.carry_counted(~mass,expected,fuel,spectrum,before,after,prepared(prefix,cap,fuel,depth,options,legal),
      ReceiptProof.joined(~mass,Assembly.assembled_model(12n,10n,fixed),cap,expected,fuel,spectrum,before,
        weighted_total(~mass,~scale,~add,~merge,~zero,~one,~prefix,~ones,~zeros,~column,~limit,~cap,~depth,~fuel,~scope),
        Budget.codec_roof_join_assembly_budget_receipt(~mass,~add,~scale,~deposit,~combine,12n,10n,cap,fixed,spectrum,fuel,
          {==},{==},{==},Prefix.codec_roof_prefix_valid_physical_rows(10n,prefix,12n,{==}),zero,one))))
