import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecPacked.bend as Pack
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/Game.bend as Game
import ./CodecArrayAll.bend as ArrayProof
import ./CodecArrayAllLaws.bend as All
import ./CodecArrayUpdate.bend as View
import ./CodecRoofBandDigitsLaws.bend as Normal
import ./CodecRoofBandFoldDigits.bend as FoldProof
import ./CodecRoofBandFoldDigitsLaws.bend as Fold
import ./CodecRoofBandSum.bend as Read
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofBinDigits.bend as BinProof
import ./CodecRoofBinDigitsLaws.bend as Bins
import ./CodecRoofHistogramDigitsLaws.bend as Laws
import ./CodecRoofLayerSupport.bend as LayerProof
import ./CodecRoofLayerSupportLaws.bend as Layer
import ./CodecRoofLayersSupport.bend as ScheduleProof
import ./CodecRoofLayersSupportLaws.bend as Schedule
import ./CodecRoofScanSupport.bend as ScanProof
import ./CodecRoofScanSupportLaws.bend as Scan
import ./CodecRoofScheduleBytes.bend as BytesProof
import ./CodecRoofScheduleBytesLaws.bend as Bytes
import ./CodecRoofPrefixConsistencyLaws.bend as Prefix
import ./CodecRoofLowerDigits.bend as LowerProof
import ./CodecRoofLowerDigitsLaws.bend as Lower

def deposit_pair(~radix: Nat,~plus: Digits.Number -> Digits.Number -> Digits.Number,~add: LowerProof.AddedAt(~radix,~plus),
  +base: Nat,+radix_ok: {radix == base : Nat},+holes: Nat,+even: Digits.Number,+odd: Digits.Number,+tree: View.Tree<Digits.Number>,
  before: Lower.Table(~base,View.build(Digits.Number,tree)),even_ok: Normal.Normal(base,even),odd_ok: Normal.Normal(base,odd)) ->
  Lower.Table(~base,Weights.deposit_pair(~plus,holes,even,odd,View.build(Digits.Number,tree))):
  +even_at = U32.from_nat(Nat.mul(holes,2n))
  updated = Sweep.add_mass(~Digits.Number,~plus,even_at,even,View.build(Digits.Number,tree))
  All.codec_array_all_add_mass(~Digits.Number,~Normal.Normal,~plus,base,(a => b => a_ok => b_ok => add(base,radix_ok,a,b,a_ok,b_ok)),
    U32.add(even_at,1),odd,updated,
    All.codec_array_all_add_mass(~Digits.Number,~Normal.Normal,~plus,base,(a => b => a_ok => b_ok => add(base,radix_ok,a,b,a_ok,b_ok)),
      even_at,even,View.build(Digits.Number,tree),before,even_ok),
    odd_ok)

def emit_next(~radix: Nat,~plus: Digits.Number -> Digits.Number -> Digits.Number,~add: LowerProof.AddedAt(~radix,~plus),
  +base: Nat,+radix_ok: {radix == base : Nat},+holes: Nat,+even: Digits.Number,+odd: Digits.Number,+tail: +List<Weights.Bin>,-histogram: Array<Digits.Number>,
  even_ok: Normal.Normal(base,even),odd_ok: Normal.Normal(base,odd),known: Lower.Table(~base,histogram),view: View.Snapshot(Digits.Number,histogram),
  resume: @next: Array<Digits.Number> -> Lower.Table(~base,next) -> Lower.Table(~base,Weights.emit_with(~plus,tail,next))) ->
  Lower.Table(~base,Weights.emit_with(~plus,tail,Weights.deposit_pair(~plus,holes,even,odd,histogram))):
  (+tree,+same) = view
  -copy = View.build(Digits.Number,tree)
  %same : Lower.Table(~base,Weights.emit_with(~plus,tail,Weights.deposit_pair(~plus,holes,even,odd,_)))
  resume(Weights.deposit_pair(~plus,holes,even,odd,View.build(Digits.Number,tree)),
    deposit_pair(~radix,~plus,~add,base,radix_ok,holes,even,odd,tree,
      ArrayProof.rewrite_table(~Digits.Number,~Normal.Normal,base,histogram,copy,Equal.sym(Array<Digits.Number>,copy,histogram,same),known),
      even_ok,odd_ok))

def histogram_emit_at(~radix: Nat,~plus: Digits.Number -> Digits.Number -> Digits.Number,~add: LowerProof.AddedAt(~radix,~plus),
  +base: Nat,+radix_ok: {radix == base : Nat},+bins: +List<Weights.Bin>,histogram: Array<Digits.Number>,
  valid: Bins.Bins(base,bins),before: Lower.Table(~base,histogram)) ->
  Lower.Table(~base,Weights.emit_with(~plus,bins,histogram)):
  match bins:
    case Nil{}: before
    case Con{Weights.Bin{+holes,+even,+odd},+tail}:
      ((even_ok,odd_ok),rest) = valid
      emit_next(~radix,~plus,~add,base,radix_ok,holes,even,odd,tail,histogram,even_ok,odd_ok,before,View.snapshot(Digits.Number,histogram),
        next => checked => histogram_emit_at(~radix,~plus,~add,base,radix_ok,tail,next,rest,checked))

def Laws.codec_roof_histogram_emit_normal(base,plus,add,bins,histogram,valid,before):
  histogram_emit_at(~base,~plus,~LowerProof.added_at(~base,~plus,~add),base,{==},bins,histogram,valid,before)

def terminal_at(~radix: Nat,~plus: Digits.Number -> Digits.Number -> Digits.Number,~add: LowerProof.AddedAt(~radix,~plus),
  +base: Nat,+radix_ok: {radix == base : Nat},accept: Bool,+bins: +List<Weights.Bin>,+holes: Nat,+odd: Bool,
  +cap: Nat,histogram: Array<Digits.Number>,valid: Bins.Bins(base,bins),before: Lower.Table(~base,histogram)) ->
  Lower.Table(~base,Merge.terminal(~plus,accept,bins,holes,odd,cap,histogram)):
  match accept:
    case False{}: before
    case True{}:
      histogram_emit_at(~radix,~plus,~add,base,radix_ok,Weights.shift(bins,holes,odd,cap),histogram,
        Bins.codec_roof_shifted_digits_normal(base,bins,holes,odd,cap,valid),before)

def Laws.codec_roof_terminal_digits_normal(base,plus,add,accept,bins,holes,odd,cap,histogram,valid,before):
  terminal_at(~base,~plus,~LowerProof.added_at(~base,~plus,~add),base,{==},accept,bins,holes,odd,cap,histogram,valid,before)

def emit_at(~radix: Nat,~merge: BinProof.EachAt(~radix,~Weights.native_add),~add: LowerProof.AddedAt(~radix,~Digits.add),
  +base: Nat,+radix_ok: {radix == base : Nat},target: Merge.Target,+depth: Nat,+allowance: Nat,+shapes: +List<Game.Shape>,
  +cap: Nat,+border: Frontier.Border,+key: Merge.Key,+bins: +List<Weights.Bin>,+extra: Nat,+odd: Bool,+fuel: Nat,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},before: Layer.TargetChecked(~Bins.Bins,~Laws.histogram_digits,base,target),
  digits: Bins.Bins(base,bins)) -> Layer.MeteredChecked(~Bins.Bins,~Laws.histogram_digits,base,
    Merge.emit(~Weights.add,target,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},key,bins,extra,odd,fuel)):
  match target:
    case Merge.More{layer}:
      Layer.codec_roof_shifted_offer_checked(~Bins.Bins,~Laws.histogram_digits,~Weights.add,
        Weights.shift(bins,extra,odd,cap),depth,allowance,base,fuel,key,layer,scope,before,
        Bins.codec_roof_shifted_digits_normal(base,bins,extra,odd,cap,digits),
        left => right => left_ok => right_ok => BinProof.native_at(~radix,~merge,base,radix_ok,left,right,left_ok,right_ok))
    case Merge.Last{histogram}:
      terminal_at(~radix,~Digits.add,~add,base,radix_ok,Upper.terminal(Merge.cursor(key),cap,border),bins,extra,odd,cap,histogram,digits,before)

def advance_at(~radix: Nat,~merge: BinProof.EachAt(~radix,~Weights.native_add),~add: LowerProof.AddedAt(~radix,~Digits.add),
  ~project: Upper.Cursor -> Merge.Key,+byte: Upper.Byte,+before: Upper.Cursor,+column: U32,+depth: Nat,+allowance: Nat,
  +shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,+base: Nat,+radix_ok: {radix == base : Nat},+bins: +List<Weights.Bin>,
  +fuel: Nat,target: Merge.Target,scope: {Nat.is_le(depth,31n) == True{} : Bool},
  digits: Bins.Bins(base,bins),checked: Layer.TargetChecked(~Bins.Bins,~Laws.histogram_digits,base,target)) ->
  Layer.MeteredChecked(~Bins.Bins,~Laws.histogram_digits,base,Merge.advance(~Weights.add,~project,
    Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},before,column,byte,bins,fuel,target)):
  Upper.Byte{_,holes,cells} = byte
  emit_at(~radix,~merge,~add,base,radix_ok,target,depth,allowance,shapes,cap,border,
    project(Upper.with_column(before,column,byte)),bins,holes,Nat.is_eq(Nat.mod(cells,2n),1n),fuel,scope,checked,digits)

def advance_normal(~radix: Nat,~merge: Bins.Each(~radix,~Weights.native_add),~add: Lower.Added(~radix,~Digits.add),
  ~project: Upper.Cursor -> Merge.Key) ->
  Scan.Advance(~(index => index),~(index => {radix == index : Nat}),~Bins.Bins,~Laws.histogram_digits,~Weights.add,~project):
  byte => before => column => depth => allowance => shapes => cap => border => base => radix_ok => bins => fuel => target => scope => _ => digits => checked =>
    advance_at(~radix,~BinProof.each_at(~radix,~Weights.native_add,~merge),~LowerProof.added_at(~radix,~Digits.add,~add),~project,
      byte,before,column,depth,allowance,shapes,cap,border,base,radix_ok,bins,fuel,target,scope,digits,checked)

def Laws.codec_roof_seeded_digits_normal(tail,plan,key):
  Layer.codec_roof_seeded_checked(~Bins.Bins,plan,key,2n+tail,(((1n,{==}),(0n,{==})),Unit{}))

def Laws.codec_roof_emit_digits_normal(base,merge,add,target,depth,allowance,shapes,cap,border,key,bins,extra,odd,fuel,scope,before,digits):
  emit_at(~base,~BinProof.each_at(~base,~Weights.native_add,~merge),~LowerProof.added_at(~base,~Digits.add,~add),
    base,{==},target,depth,allowance,shapes,cap,border,key,bins,extra,odd,fuel,scope,before,digits)

def Laws.codec_roof_grouped_scan_digits_normal(base,merge,add,project,source,options,depth,allowance,shapes,cap,border,fuel,target,depth_ok,byte_bounds,prior,checked):
  Scan.codec_roof_grouped_scan_checked(~(index => index),~(index => {base == index : Nat}),~Bins.Bins,~Laws.histogram_digits,~Weights.add,~project,
    ~advance_normal(~base,~merge,~add,~project),source,options,depth,allowance,shapes,cap,border,base,{==},fuel,target,depth_ok,byte_bounds,prior,checked)

def include(+base: Nat,amount: Digits.Number,+index: Nat,+rest: +List<Band.Upper>,
  ok: Normal.Normal(base,amount),known: Fold.Terms(base,rest)) ->
  Fold.Terms(base,Merge.include(amount,index,rest)):
  match amount:
    case Digits.NumberZero{}: known
    case Digits.NumberDigit{_,_}: (ok,known)

def use_read(+base: Nat,+left: Nat,+index: Nat,-before: Array<Digits.Number> & Digits.Number,-after: Array<Digits.Number> & Digits.Number,
  +more: +List<Band.Upper>,same: {before == after : Array<Digits.Number> & Digits.Number},
  valid: Fold.Terms(base,Merge.terms(left,index,after,more))) ->
  Fold.Terms(base,Merge.terms(left,index,before,more)):
  %Equal.sym(Array<Digits.Number> & Digits.Number,before,after,same) : Fold.Terms(base,Merge.terms(left,index,_,more))
  valid

def coeff_ok(+base: Nat,+tree: View.Tree<Digits.Number>,+index: Nat,ready: Lower.Table(~base,View.build(Digits.Number,tree))) ->
  Normal.Normal(base,Sum.coefficient(tree,index)):
  All.codec_array_all_read(~Digits.Number,~Normal.Normal,View.build(Digits.Number,tree),base,U32.from_nat(index),
    Sum.coefficient(tree,index),ready,Read.read_exact(tree,index))

def terms(+base: Nat,left: Nat,+index: Nat,+tree: View.Tree<Digits.Number>,+prior: +List<Band.Upper>,
  +ready: Lower.Table(~base,View.build(Digits.Number,tree)),prior_ok: Fold.Terms(base,prior)) ->
  Fold.Terms(base,Merge.terms(left,index,Array.get(Digits.Number,View.build(Digits.Number,tree),U32.from_nat(index)),prior)):
  match left:
    case 0n:
      -table = View.build(Digits.Number,tree)
      +amount = Sum.coefficient(tree,index)
      use_read(base,0n,index,Array.get(Digits.Number,table,U32.from_nat(index)),(table,amount),prior,Read.read_exact(tree,index),
        include(base,amount,index,prior,coeff_ok(base,tree,index,ready),prior_ok))
    case 1n++k:
      -table = View.build(Digits.Number,tree)
      +amount = Sum.coefficient(tree,index)
      use_read(base,1n+k,index,Array.get(Digits.Number,table,U32.from_nat(index)),(table,amount),prior,Read.read_exact(tree,index),
        terms(base,k,1n+index,tree,Merge.include(amount,index,prior),ready,
          include(base,amount,index,prior,coeff_ok(base,tree,index,ready),prior_ok)))

def finish(+base: Nat,+remaining: Nat,+cap: Nat,+peak: Merge.Sizes,-table: Array<Digits.Number>,
  ready: Lower.Table(~base,table),view: View.Snapshot(Digits.Number,table)) ->
  Fold.Ready(base,Merge.finish(Merge.Running{remaining,Merge.Last{table}},cap,peak)):
  (+tree,+same) = view
  -copy = View.build(Digits.Number,tree)
  %same : Fold.Ready(base,Merge.finish(Merge.Running{remaining,Merge.Last{_}},cap,peak))
  terms(base,Nat.sub(Upper.spectrum_slots(cap),1n),0n,tree,[],
    ArrayProof.rewrite_table(~Digits.Number,~Normal.Normal,base,table,copy,Equal.sym(Array<Digits.Number>,copy,table,same),ready),Unit{})

def Laws.codec_roof_finished_histogram_normal(base,remaining,cap,peak,histogram,ready):
  finish(base,remaining,cap,peak,histogram,ready,View.snapshot(Digits.Number,histogram))

def finish_normal(+base: Nat,+cap: Nat,+peak: Merge.Sizes,state: Merge.Metered,ready: Layer.MeteredChecked(~Bins.Bins,~Laws.histogram_digits,base,state)) ->
  Fold.Ready(base,Merge.finish(state,cap,peak)):
  match state:
    case Merge.Running{remaining,Merge.Last{histogram}}:
      finish(base,remaining,cap,peak,histogram,ready,View.snapshot(Digits.Number,histogram))
    case Merge.Running{_,Merge.More{_}}: Unit{}
    case Merge.Full{_,_}: Unit{}
    case Merge.FuelOut{_}: Unit{}

def finish_view(~radix: Nat,~merge: Bins.Each(~radix,~Weights.native_add),~add: Lower.Added(~radix,~Digits.add),
  ~project: Upper.Cursor -> Merge.Key,+depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,
  +base: Nat,+radix_ok: {radix == base : Nat},+options: +List<Upper.Byte>,+shapes: +List<Game.Shape>,-table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,
  +fuel: Nat,+peak: Merge.Sizes,scope: {Nat.is_le(depth,31n) == True{} : Bool},bounded: {Upper.bytes_bounded(options) == True{} : Bool},
  prior: Layer.LayerChecked(~Bins.Bins,base,Merge.Layer{table,sizes,span}),view: View.Snapshot(Merge.Slot,table)) ->
  Fold.Ready(base,Merge.finish(Merge.scan_layer(~Weights.add,~project,Merge.layout_limited(depth,allowance),
    options,shapes,cap,border,Merge.Layer{table,sizes,span},fuel,Schedule.terminal_target(cap)),cap,peak)):
  (+tree,+same) = view
  +plan = Merge.layout_limited(depth,allowance)
  %same : Fold.Ready(base,Merge.finish(Merge.scan_layer(~Weights.add,~project,plan,
    options,shapes,cap,border,Merge.Layer{_,sizes,span},fuel,Schedule.terminal_target(cap)),cap,peak))
  finish_normal(base,cap,peak,
    Merge.scan_layer(~Weights.add,~project,plan,options,shapes,cap,border,Merge.Layer{View.build(Merge.Slot,tree),sizes,span},fuel,Schedule.terminal_target(cap)),
    Scan.codec_roof_grouped_scan_checked(~(index => index),~(index => {radix == index : Nat}),~Bins.Bins,~Laws.histogram_digits,~Weights.add,~project,
      ~advance_normal(~radix,~merge,~add,~project),Merge.Layer{View.build(Merge.Slot,tree),sizes,span},
      options,depth,allowance,shapes,cap,border,base,radix_ok,fuel,Schedule.terminal_target(cap),scope,Bytes.codec_roof_schedule_bytes_fit(options,bounded),
      ArrayProof.rewrite_table(~Merge.Slot,~Layer.slot_checked(~Bins.Bins),base,table,View.build(Merge.Slot,tree),
        Equal.sym(Array<Merge.Slot>,View.build(Merge.Slot,tree),table,same),prior),
      LowerProof.zeroes(base,Pack.slot_depth(Upper.spectrum_slots(cap)))))

def finish_scan(~radix: Nat,~merge: Bins.Each(~radix,~Weights.native_add),~add: Lower.Added(~radix,~Digits.add),
  ~project: Upper.Cursor -> Merge.Key,+depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,
  +base: Nat,+radix_ok: {radix == base : Nat},+options: +List<Upper.Byte>,+shapes: +List<Game.Shape>,source: Merge.Layer,+fuel: Nat,+peak: Merge.Sizes,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},bounded: {Upper.bytes_bounded(options) == True{} : Bool},
  prior: Layer.LayerChecked(~Bins.Bins,base,source)) ->
  Fold.Ready(base,Merge.finish(Merge.scan_layer(~Weights.add,~project,Merge.layout_limited(depth,allowance),
    options,shapes,cap,border,source,fuel,Schedule.terminal_target(cap)),cap,peak)):
  Merge.Layer{table,sizes,span} = source
  finish_view(~radix,~merge,~add,~project,depth,allowance,cap,border,base,radix_ok,options,shapes,table,sizes,span,fuel,peak,
    scope,bounded,prior,View.snapshot(Merge.Slot,table))

def no_stage_guard(+_index: Nat,+_stages: +List<Upper.Stage>) -> Data:
  Unit

def advance_stage_guard(+_base: Nat,+_stage: Upper.Stage,+_rest: +List<Upper.Stage>,_prior: Unit) -> Unit:
  Unit{}

def cutoff_normal(+base: Nat,remaining: Nat,peak: Merge.Sizes) -> Fold.Ready(base,Merge.Cutoff{remaining,peak}):
  Unit{}

def finish_stage(~radix: Nat,~merge: Bins.Each(~radix,~Weights.native_add),~add: Lower.Added(~radix,~Digits.add),
  ~project: Upper.Cursor -> Merge.Key,+depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool}) ->
  Schedule.FinalChecked(~Bins.Bins,~(index => {radix == index : Nat}),~no_stage_guard,~project,~Fold.Ready,depth,allowance,cap,border):
  base => radix_ok => options => shapes => source => fuel => peak => bounded => _ => prior =>
    finish_scan(~radix,~merge,~add,~project,depth,allowance,cap,border,base,radix_ok,options,shapes,source,fuel,peak,scope,bounded,prior)

def Laws.codec_roof_native_masked_spectrum_normal(base,merge,add,fixed,ones,zeros,depth,allowance,cap,fuel,plans,border,depth_ok,one):
  +plan = Merge.layout_limited(depth,allowance)
  +key = Merge.relaxed_key(Upper.initial())
  +columns = Bound.columns(fixed,ones,zeros)
  +stages = Upper.stages(columns,plans)
  %Equal.sym(Merge.Spectrum,Merge.begin(~Merge.scan_layer(~Weights.add,~Merge.relaxed_key),~Merge.relaxed_key,columns,plan,cap,fuel,Frontier.Plan{plans,border}),
    Merge.layers(~Merge.scan_layer(~Weights.add,~Merge.relaxed_key),stages,plan,cap,border,Merge.seeded_layer(plan,key),fuel,Merge.Size{1n,1n}),{==}) :
    Fold.Ready(base,_)
  Schedule.codec_roof_schedule_checked(~(index => index),~(index => {base == index : Nat}),~no_stage_guard,~Bins.Bins,~Laws.histogram_digits,~Merge.relaxed_key,~Fold.Ready,
    ~advance_normal(~base,~merge,~add,~Merge.relaxed_key),~(_ => proof => proof),~advance_stage_guard,
    ~(_ => _ => proof => proof),~cutoff_normal,stages,
    depth,allowance,cap,border,base,{==},Merge.seeded_layer(plan,key),fuel,Merge.Size{1n,1n},depth_ok,
    Bytes.codec_roof_masked_schedule_bytes_bounded(fixed,ones,zeros,plans),Unit{},
    Layer.codec_roof_seeded_checked(~Bins.Bins,plan,key,base,((one,(0n,{==})),Unit{})),
    finish_stage(~base,~merge,~add,~Merge.relaxed_key,depth,allowance,cap,border,depth_ok))

def spectrum_normal(~merge: Bins.Each(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),~Weights.native_add),~add: Lower.Added(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),~Digits.add),
  +prefix: +List<Bool>,+ones: U32,+zeros: U32,+depth: Nat,+cap: Nat,+fuel: Nat,plan: Frontier.Plan,
  scope: {Nat.is_le(depth,31n) == True{} : Bool}) ->
  Fold.Ready(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Merge.begin(~Merge.scan_layer(~Weights.add,~Merge.relaxed_key),~Merge.relaxed_key,
    Bound.columns(Upper.masks(10n,prefix),ones,zeros),Merge.layout_limited(depth,2097152n),cap,fuel,plan)):
  Frontier.Plan{plans,border} = plan
  Laws.codec_roof_native_masked_spectrum_normal(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),~merge,~add,Upper.masks(10n,prefix),ones,zeros,depth,2097152n,
    cap,fuel,plans,border,scope,LowerProof.native_one())

def query_normal(cache: Maybe<&1,Band.Cache>,+options: +List<+List<Upper.Byte>>,+layout: Merge.Layout,+cap: Nat,+fuel: Nat,
  lower: Lower.Cache(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),cache),
  upper: Fold.Ready(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Merge.begin(~Merge.scan_layer(~Weights.add,~Merge.relaxed_key),~Merge.relaxed_key,options,layout,cap,fuel,Frontier.compile()))) ->
  Fold.Output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Bound.result(Merge.query(~Merge.relaxed_key,cache,options,layout,cap,fuel))):
  match cache:
    case None{}: (0n,{==})
    case Some{table}:
      +spectrum = Merge.begin(~Merge.scan_layer(~Weights.add,~Merge.relaxed_key),~Merge.relaxed_key,options,layout,cap,fuel,Frontier.compile())
      FoldProof.transport_output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Merge.join_count(spectrum,table,fuel),Merge.query(~Merge.relaxed_key,Some{table},options,layout,cap,fuel),
        {==},Fold.codec_roof_join_cache_normal(table,spectrum,fuel,lower,upper))

def scan_normal(~merge: Bins.Each(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),~Weights.native_add),~add: Lower.Added(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),~Digits.add),
  legal: Bool,+prefix: +List<Bool>,+ones: U32,+zeros: U32,+depth: Nat,+cap: Nat,+fuel: Nat,scope: {Nat.is_le(depth,31n) == True{} : Bool}) ->
  Fold.Output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Bound.result(Bound.scan(legal,Prefix.key(cap),Upper.masks(10n,prefix),Bound.columns(Upper.masks(10n,prefix),ones,zeros),depth,cap,fuel))):
  match legal:
    case False{}: (0n,{==})
    case True{}:
      +fixed = Upper.masks(10n,prefix)
      +options = Bound.columns(fixed,ones,zeros)
      +layout = Merge.layout_limited(depth,2097152n)
      cache = Band.build(Prefix.key(cap),12n,fixed)
      -query = Merge.query(~Merge.relaxed_key,cache,options,layout,cap,fuel)
      -report = Bound.scan(True{},Prefix.key(cap),fixed,options,depth,cap,fuel)
      FoldProof.transport_output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),query,report,{==},query_normal(cache,options,layout,cap,fuel,
        Lower.codec_roof_native_prefix_cache_normal(prefix,cap),
        spectrum_normal(~merge,~add,prefix,ones,zeros,depth,cap,fuel,Frontier.compile(),scope)))

def Laws.codec_roof_masked_measure_normal(merge,add,prefix,ones,zeros,depth,cap,fuel,scope):
  +fixed = Upper.masks(10n,prefix)
  +options = Bound.columns(fixed,ones,zeros)
  +legal = List.all(&2,+List<Upper.Byte>,Upper.nonempty,options)
  -report = Bound.measure(Prefix.key(cap),fixed,Bound.Restriction{ones,zeros},depth,cap,fuel)
  -scan = Bound.scan(legal,Prefix.key(cap),fixed,options,depth,cap,fuel)
  FoldProof.transport_output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),scan,report,{==},scan_normal(~merge,~add,legal,prefix,ones,zeros,depth,cap,fuel,scope))

def native_merge() -> Bins.Each(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),~Weights.native_add):
  tag => left => right => a => b => Normal.codec_roof_native_merge_add_normal(tag,left,right,a,b)

def Laws.codec_roof_native_masked_measure_normal(prefix,ones,zeros,depth,cap,fuel,scope):
  Laws.codec_roof_masked_measure_normal(~native_merge(),~LowerProof.native_add(),prefix,ones,zeros,depth,cap,fuel,scope)
