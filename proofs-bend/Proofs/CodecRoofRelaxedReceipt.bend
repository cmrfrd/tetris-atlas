import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofDot.bend as Dot
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofJointBudget.bend as BudgetProof
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofPrefixConsistency.bend as LimitsProof
import ./CodecRoofPrefixConsistencyLaws.bend as Limits
import ./CodecRoofStageBudget.bend as Width
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofRelaxedBins.bend as BinProof
import ./CodecRoofRelaxedBinsLaws.bend as Bins
import ./CodecRoofRelaxedReceiptLaws.bend as Laws
import ./CodecRoofRelaxedWeight.bend as WeightProof
import ./CodecRoofRepresentativeLaws.bend as Rep
import ./CodecRoofWeightedPolynomialLaws.bend as Native
import ./CodecRoofRelaxedWeightLaws.bend as Weight
import ./CodecRoofSparseWeight.bend as SparseProof
import ./CodecRoofSparseWeightLaws.bend as Sparse
import ./CodecRoofSpectrumShape.bend as ShapeProof
import ./CodecRoofSpectrumShapeLaws.bend as Shape

def inputs(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+stages: +List<Upper.Stage>) -> Sparse.Query<Weight.Input>:
  Sparse.Query{Weight.Input{model,cap,border,stages,Upper.head_options(stages),Upper.initial(),[]},model,120n,cap,2n}

def upper_input(+query: Sparse.Query<Weight.Input>) -> Weight.Input:
  Sparse.Query{source,_,_,_,_} = query
  source

def range_total(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+stages: +List<Upper.Stage>,size: Nat) ->
  {Dot.dot(~Sparse.Query<Weight.Input>,~Sparse.bin(~Weight.Input,~Weight.bins),~Sparse.weight(~Weight.Input),inputs(model,cap,border,stages),size) ==
    Weight.total(upper_input(inputs(model,cap,border,stages)),size) : Nat}:
  match size:
    case 0n: {==}
    case 1n++k:
      +query = inputs(model,cap,border,stages)
      +data = upper_input(query)
      +e = Nat.mul(Weight.bins(data,k,False{}),Weight.lower_for(data,k,False{}))
      +o = Nat.mul(Weight.bins(data,k,True{}),Weight.lower_for(data,k,True{}))
      Equal.cong(Nat,Nat,z => Nat.add(e,Nat.add(o,z)),Dot.dot(~Sparse.Query<Weight.Input>,~Sparse.bin(~Weight.Input,~Weight.bins),~Sparse.weight(~Weight.Input),query,k),
        Weight.total(data,k),range_total(model,cap,border,stages,k))

def same_sum(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+stages: +List<Upper.Stage>) ->
  {Sparse.readout(~Weight.Input,~Weight.bins,inputs(model,cap,border,stages),Weight.reserved(cap),0n,0n) == Weight.dot(model,cap,border,stages) : Nat}:
  +query = inputs(model,cap,border,stages)
  +size = Weight.reserved(cap)
  +span = Nat.add(size,0n)
  +ordered = Sparse.readout(~Weight.Input,~Weight.bins,query,size,0n,0n)
  +first = Dot.dot(~Sparse.Query<Weight.Input>,~Sparse.bin(~Weight.Input,~Weight.bins),~Sparse.weight(~Weight.Input),query,span)
  +second = Weight.total(upper_input(query),span)
  Equal.trans(Nat,ordered,first,Weight.dot(model,cap,border,stages),
    Dot.readout_exact(~Sparse.Query<Weight.Input>,~Sparse.bin(~Weight.Input,~Weight.bins),~Sparse.weight(~Weight.Input),query,size,0n,0n,{==}),
    Equal.trans(Nat,first,second,Weight.dot(model,cap,border,stages),range_total(model,cap,border,stages,span),
      Equal.cong(Nat,Nat,n => Weight.total(upper_input(query),n),span,size,A.add_zero(size))))

def physical_total(~mass: Digits.Number -> Nat,+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+stages: +List<Upper.Stage>,
  result: Merge.Spectrum,agrees: Sparse.Agrees(~Weight.Input,~mass,~Weight.bins,inputs(model,cap,border,stages),result),
  same: {Laws.population(model,cap,border,stages) == Weight.dot(model,cap,border,stages) : Nat}) ->
  Laws.Total(~mass,model,cap,Laws.population(model,cap,border,stages),result):
  match result:
    case Merge.Cutoff{_,_}: Unit{}
    case Merge.Closed{+terms,_,_}:
      +from_sparse = Sparse.readout(~Weight.Input,~Weight.bins,inputs(model,cap,border,stages),Weight.reserved(cap),0n,0n)
      +dot = Weight.dot(model,cap,border,stages)
      +physical = Laws.population(model,cap,border,stages)
      Equal.trans(Nat,Budget.total(~mass,model,120n,cap,2n,terms),from_sparse,physical,agrees,
        Equal.trans(Nat,from_sparse,dot,physical,same_sum(model,cap,border,stages),Equal.sym(Nat,physical,dot,same)))

def weighted_readout(~mass: Digits.Number -> Nat,~add: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  ~merge_add: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Weights.native_add(0n,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  ~fixed: +List<Count.Fixed>,~ones: U32,~zeros: U32,~plans: +List<+List<Game.Shape>>,~border: Frontier.Border,
  ~cap: Nat,~depth: Nat,~allowance: Nat,~fuel: Nat,~ready: Bins.Certified(border,Laws.schedule(fixed,ones,zeros,plans)),
  ~width: {Nat.is_le(List.length(&2,Count.Fixed,fixed),10n) == True{} : Bool},~scope: {Nat.is_le(depth,31n) == True{} : Bool},
  ~zero: {mass(Digits.NumberZero{}) == 0n : Nat},~one: {mass(Digits.single(1n)) == 1n : Nat},
  ~model: Polynomial.Polynomial) ->
  Sparse.Agrees(~Weight.Input,~mass,~Weight.bins,inputs(model,cap,border,Laws.schedule(fixed,ones,zeros,plans)),
    Laws.spectrum(fixed,ones,zeros,depth,allowance,cap,fuel,Frontier.Plan{plans,border})):
  +result = Laws.spectrum(fixed,ones,zeros,depth,allowance,cap,fuel,Frontier.Plan{plans,border})
  Sparse.codec_roof_sparse_weighted_readout(~Weight.Input,~mass,~Weight.bins,~inputs(model,cap,border,Laws.schedule(fixed,ones,zeros,plans)),
    ~Laws.spectrum(fixed,ones,zeros,depth,allowance,cap,fuel,Frontier.Plan{plans,border}),
    ~(h => p => within => Bins.codec_roof_native_masked_physical_bin(~mass,~add,~merge_add,depth,allowance,cap,border,h,p,fixed,ones,zeros,plans,fuel,
      ready,width,scope,within,zero,one)),
    zero,result,{==},Shape.codec_roof_scheduler_spectrum_shape(~Merge.scan_layer(~Weights.add,~Merge.relaxed_key),~Merge.relaxed_key,
      Bound.columns(fixed,ones,zeros),Merge.layout_limited(depth,allowance),cap,fuel,Frontier.Plan{plans,border}))

def Laws.codec_roof_native_masked_weighted_total(mass,add,merge_add,fixed,ones,zeros,plans,border,cap,depth,allowance,fuel,ready,width,scope,zero,one,model):
  +stages = Laws.schedule(fixed,ones,zeros,plans)
  +result = Laws.spectrum(fixed,ones,zeros,depth,allowance,cap,fuel,Frontier.Plan{plans,border})
  physical_total(~mass,model,cap,border,stages,result,
    weighted_readout(~mass,~add,~merge_add,~fixed,~ones,~zeros,~plans,~border,~cap,~depth,~allowance,~fuel,~ready,~width,~scope,~zero,~one,~model),
    Weight.codec_roof_relaxed_masked_weighted_bins(fixed,ones,zeros,plans,model,cap,border,width))

def joined(~mass: Digits.Number -> Nat,+model: Polynomial.Polynomial,+cap: Nat,+expected: Nat,+fuel: Nat,
  result: Merge.Spectrum,-report: Merge.Report,physical: Laws.Total(~mass,model,cap,expected,result),
  native: Budget.Receipt(~mass,model,120n,cap,2n,fuel,result,report)) ->
  Budget.Counted(~mass,expected,fuel,result,report):
  match result:
    case Merge.Cutoff{_,_}: native
    case Merge.Closed{+terms,_,_}:
      (+value,(done,known)) = native
      (value,(done,Equal.trans(Nat,mass(value),Budget.total(~mass,model,120n,cap,2n,terms),expected,known,physical)))

def width_ok(+prefix: +List<Bool>) -> {Nat.is_le(List.length(&2,Count.Fixed,Upper.masks(10n,prefix)),10n) == True{} : Bool}:
  +length = List.length(&2,Count.Fixed,Upper.masks(10n,prefix))
  A.le_left(10n,length,10n,Equal.sym(Nat,length,10n,Width.masks_length(10n,prefix)),A.le_refl(10n))

def Laws.codec_roof_native_masked_join_receipt(mass,add,merge_add,scale,deposit,combine,prefix,ones,zeros,plans,border,cap,depth,allowance,fuel,ready,scope,zero,one):
  +fixed = Upper.masks(10n,prefix)
  +model = Assembly.assembled_model(12n,10n,fixed)
  +stages = Laws.schedule(fixed,ones,zeros,plans)
  +population = Laws.population(model,cap,border,stages)
  +plan : Frontier.Plan = Frontier.Plan{plans,border}
  +result = Laws.spectrum(fixed,ones,zeros,depth,allowance,cap,fuel,plan)
  +report = Laws.prepared_report(prefix,ones,zeros,depth,allowance,cap,fuel,plan)
  joined(~mass,model,cap,population,fuel,result,report,
    Laws.codec_roof_native_masked_weighted_total(~mass,~add,~merge_add,~Upper.masks(10n,prefix),~ones,~zeros,~plans,~border,~cap,~depth,~allowance,~fuel,
      ~ready,~width_ok(prefix),~scope,~zero,~one,model),
    Budget.codec_roof_join_assembly_budget_receipt(~mass,~(a => b => add(a,b)),~scale,~deposit,~combine,12n,10n,cap,fixed,result,fuel,
      {==},{==},{==},Limits.codec_roof_prefix_valid_physical_rows(10n,prefix,12n,{==}),zero,one))

def prepared_measure_with(~scan: Merge.StageScan(),+prefix: +List<Bool>,+ones: U32,+zeros: U32,+cap: Nat,+depth: Nat,+fuel: Nat,
  legal: {Laws.allows(prefix,ones,zeros) == True{} : Bool}) ->
  {Laws.prepared_report_with(~scan,prefix,ones,zeros,depth,2097152n,cap,fuel,Frontier.compile()) ==
    Bound.measure_with(~scan,Limits.key(cap),Upper.masks(10n,prefix),Bound.Restriction{ones,zeros},depth,cap,fuel) : Merge.Report}:
  +fixed = Upper.masks(10n,prefix)
  +key = Limits.key(cap)
  +options = Bound.columns(fixed,ones,zeros)
  +layout = Merge.layout_limited(depth,2097152n)
  +report = Laws.prepared_report_with(~scan,prefix,ones,zeros,depth,2097152n,cap,fuel,Frontier.compile())
  +query = Merge.query_with(~scan,~Merge.relaxed_key,Band.build(key,12n,fixed),options,layout,cap,fuel)
  Equal.trans(Merge.Report,report,query,Bound.measure_with(~scan,key,fixed,Bound.Restriction{ones,zeros},depth,cap,fuel),
    Equal.cong(Maybe<&1,Band.Cache>,Merge.Report,cache => Merge.query_with(~scan,~Merge.relaxed_key,cache,options,layout,cap,fuel),
      Some{Native.prepared(12n,10n,cap,fixed)},Band.build(key,12n,fixed),
      Equal.sym(Maybe<&1,Band.Cache>,Band.build(key,12n,fixed),Some{Native.prepared(12n,10n,cap,fixed)},LimitsProof.prepared_cache(prefix,cap))),
    Equal.cong(Bool,Merge.Report,ok => Bound.scan_with(~scan,ok,key,fixed,options,depth,cap,fuel),
      True{},Laws.allows(prefix,ones,zeros),Equal.sym(Bool,Laws.allows(prefix,ones,zeros),True{},legal)))

def carry_counted(~mass: Digits.Number -> Nat,+expected: Nat,+fuel: Nat,+spectrum: Merge.Spectrum,+prepared: Merge.Report,+actual: Merge.Report,
  same: {prepared == actual : Merge.Report},receipt: Budget.Counted(~mass,expected,fuel,spectrum,prepared)) ->
  Budget.Counted(~mass,expected,fuel,spectrum,actual):
  %same : Budget.Counted(~mass,expected,fuel,spectrum,_)
  receipt

def Laws.codec_roof_native_masked_measure_receipt(mass,add,merge_add,scale,deposit,combine,prefix,ones,zeros,cap,depth,fuel,scope,zero,one,legal):
  +fixed = Upper.masks(10n,prefix)
  +plan = Frontier.compile()
  +model = Assembly.assembled_model(12n,10n,fixed)
  +population = Laws.population(model,cap,Rep.border(plan),Laws.schedule(fixed,ones,zeros,Rep.checks(plan)))
  carry_counted(~mass,population,fuel,Laws.spectrum(fixed,ones,zeros,depth,2097152n,cap,fuel,plan),
    Laws.prepared_report(prefix,ones,zeros,depth,2097152n,cap,fuel,plan),
    Bound.measure(Limits.key(cap),fixed,Bound.Restriction{ones,zeros},depth,cap,fuel),
    prepared_measure_with(~Merge.scan_layer(~Weights.add,~Merge.relaxed_key),prefix,ones,zeros,cap,depth,fuel,legal),
    Laws.codec_roof_native_masked_join_receipt(~mass,~add,~merge_add,~scale,~deposit,~combine,~prefix,~ones,~zeros,
      ~Rep.checks(Frontier.compile()),~Rep.border(Frontier.compile()),~cap,~depth,~2097152n,~fuel,
      ~Bins.codec_roof_relaxed_compiled_geometry(Bound.columns(Upper.masks(10n,prefix),ones,zeros),Game.pieces()),~scope,~zero,~one))
