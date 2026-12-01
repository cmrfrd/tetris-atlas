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
import ./CodecRoofStageBudget.bend as Budget
import ./CodecRoofLowerDigits.bend as LowerProof
import ./CodecRoofLowerDigitsLaws.bend as Lower

def closed(~base: Nat,~plus: Digits.Number -> Digits.Number -> Digits.Number,~add: Lower.Added(~base,~plus)) ->
  All.Closed(~Digits.Number,~Lower.Digit(~base),~plus):
  _ => old => amount => old_ok => amount_ok => add(old,amount,old_ok,amount_ok)

def deposit_pair(~base: Nat,~plus: Digits.Number -> Digits.Number -> Digits.Number,~add: Lower.Added(~base,~plus),
  +holes: Nat,+even: Digits.Number,+odd: Digits.Number,+tree: View.Tree<Digits.Number>,
  before: Lower.Table(~base,View.build(Digits.Number,tree)),even_ok: Normal.Normal(base,even),odd_ok: Normal.Normal(base,odd)) ->
  Lower.Table(~base,Weights.deposit_pair(~plus,holes,even,odd,View.build(Digits.Number,tree))):
  +even_at = U32.from_nat(Nat.mul(holes,2n))
  updated = Sweep.add_mass(~Digits.Number,~plus,even_at,even,View.build(Digits.Number,tree))
  All.codec_array_all_add_mass(~Digits.Number,~Lower.Digit(~base),~plus,~closed(~base,~plus,~add),0n,U32.add(even_at,1),odd,updated,
    All.codec_array_all_add_mass(~Digits.Number,~Lower.Digit(~base),~plus,~closed(~base,~plus,~add),0n,even_at,even,View.build(Digits.Number,tree),before,even_ok),
    odd_ok)

def emit_next(~base: Nat,~plus: Digits.Number -> Digits.Number -> Digits.Number,~add: Lower.Added(~base,~plus),
  +holes: Nat,+even: Digits.Number,+odd: Digits.Number,+tail: +List<Weights.Bin>,-histogram: Array<Digits.Number>,
  even_ok: Normal.Normal(base,even),odd_ok: Normal.Normal(base,odd),known: Lower.Table(~base,histogram),view: View.Snapshot(Digits.Number,histogram),
  resume: @next: Array<Digits.Number> -> Lower.Table(~base,next) -> Lower.Table(~base,Weights.emit_with(~plus,tail,next))) ->
  Lower.Table(~base,Weights.emit_with(~plus,tail,Weights.deposit_pair(~plus,holes,even,odd,histogram))):
  (+tree,+same) = view
  -copy = View.build(Digits.Number,tree)
  %same : Lower.Table(~base,Weights.emit_with(~plus,tail,Weights.deposit_pair(~plus,holes,even,odd,_)))
  resume(Weights.deposit_pair(~plus,holes,even,odd,View.build(Digits.Number,tree)),
    deposit_pair(~base,~plus,~add,holes,even,odd,tree,
      ArrayProof.rewrite_table(~Digits.Number,~Lower.Digit(~base),0n,histogram,copy,Equal.sym(Array<Digits.Number>,copy,histogram,same),known),
      even_ok,odd_ok))

def Laws.codec_roof_histogram_emit_normal(base,plus,add,bins,histogram,valid,before):
  match bins:
    case Nil{}: before
    case Con{Weights.Bin{+holes,+even,+odd},+tail}:
      ((even_ok,odd_ok),rest) = valid
      emit_next(~base,~plus,~add,holes,even,odd,tail,histogram,even_ok,odd_ok,before,View.snapshot(Digits.Number,histogram),
        next => checked => Laws.codec_roof_histogram_emit_normal(~base,~plus,~add,tail,next,rest,checked))

def Laws.codec_roof_terminal_digits_normal(base,plus,add,accept,bins,holes,odd,cap,histogram,valid,before):
  match accept:
    case False{}: before
    case True{}:
      Laws.codec_roof_histogram_emit_normal(~base,~plus,~add,Weights.shift(bins,holes,odd,cap),histogram,
        Bins.codec_roof_shifted_digits_normal(base,bins,holes,odd,cap,valid),before)

def Laws.codec_roof_seeded_digits_normal(tail,plan,key):
  Layer.codec_roof_seeded_checked(~Laws.digit_bins(~2n+tail),plan,key,0n,(((1n,{==}),(0n,{==})),Unit{}))

def Laws.codec_roof_emit_digits_normal(base,merge,add,target,depth,allowance,shapes,cap,border,key,bins,extra,odd,fuel,limit,scope,before,digits):
  match target:
    case Merge.More{layer}:
      Layer.codec_roof_shifted_offer_checked(~Laws.digit_bins(~base),~Laws.digit_histogram(~base),~Weights.add,
        Weights.shift(bins,extra,odd,cap),depth,allowance,limit,fuel,key,layer,scope,before,
        Bins.codec_roof_shifted_digits_normal(base,bins,extra,odd,cap,digits),
        _ => left => right => left_ok => right_ok => Bins.codec_roof_native_bins_normal(~base,~merge,left,right,left_ok,right_ok))
    case Merge.Last{histogram}:
      Laws.codec_roof_terminal_digits_normal(~base,~Digits.add,~add,Upper.terminal(Merge.cursor(key),cap,border),bins,extra,odd,cap,histogram,digits,before)

def advance_digit(~base: Nat,~merge: Bins.Each(~base,~Weights.native_add),~add: Lower.Added(~base,~Digits.add),
  ~project: Upper.Cursor -> Merge.Key,+byte: Upper.Byte,+before: Upper.Cursor,+column: U32,+depth: Nat,+allowance: Nat,
  +shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,+bins: +List<Weights.Bin>,+fuel: Nat,+limit: Nat,target: Merge.Target,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},digits: Bins.Bins(base,bins),checked: Laws.TargetNormal(~base,Nat.add(limit,7n),target)) ->
  Laws.MeteredNormal(~base,Nat.add(limit,7n),Merge.advance(~Weights.add,~project,
    Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},before,column,byte,bins,fuel,target)):
  Upper.Byte{_,holes,cells} = byte
  Laws.codec_roof_emit_digits_normal(~base,~merge,~add,target,depth,allowance,shapes,cap,border,
    project(Upper.with_column(before,column,byte)),bins,holes,Nat.is_eq(Nat.mod(cells,2n),1n),fuel,Nat.add(limit,7n),scope,checked,digits)

def advance_digits(~base: Nat,~merge: Bins.Each(~base,~Weights.native_add),~add: Lower.Added(~base,~Digits.add),~project: Upper.Cursor -> Merge.Key) ->
  Scan.Advance(~Laws.digit_bins(~base),~Laws.digit_histogram(~base),~Weights.add,~project):
  byte => before => column => depth => allowance => shapes => cap => border => limit => bins => fuel => target => scope => _ => digits => checked =>
    advance_digit(~base,~merge,~add,~project,byte,before,column,depth,allowance,shapes,cap,border,bins,fuel,limit,target,scope,digits,checked)

def Laws.codec_roof_grouped_scan_digits_normal(base,merge,add,project,source,options,depth,allowance,shapes,cap,border,fuel,limit,target,depth_ok,byte_bounds,prior,checked):
  Scan.codec_roof_grouped_scan_checked(~Laws.digit_bins(~base),~Laws.digit_histogram(~base),~Weights.add,~project,
    ~advance_digits(~base,~merge,~add,~project),source,options,depth,allowance,shapes,cap,border,limit,fuel,target,depth_ok,byte_bounds,prior,checked)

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

def coeff_ok(~base: Nat,+tree: View.Tree<Digits.Number>,+index: Nat,ready: Lower.Table(~base,View.build(Digits.Number,tree))) ->
  Normal.Normal(base,Sum.coefficient(tree,index)):
  All.codec_array_all_read(~Digits.Number,~Lower.Digit(~base),View.build(Digits.Number,tree),0n,U32.from_nat(index),
    Sum.coefficient(tree,index),ready,Read.read_exact(tree,index))

def terms(~base: Nat,left: Nat,+index: Nat,+tree: View.Tree<Digits.Number>,+prior: +List<Band.Upper>,
  +ready: Lower.Table(~base,View.build(Digits.Number,tree)),prior_ok: Fold.Terms(base,prior)) ->
  Fold.Terms(base,Merge.terms(left,index,Array.get(Digits.Number,View.build(Digits.Number,tree),U32.from_nat(index)),prior)):
  match left:
    case 0n:
      -table = View.build(Digits.Number,tree)
      +amount = Sum.coefficient(tree,index)
      use_read(base,0n,index,Array.get(Digits.Number,table,U32.from_nat(index)),(table,amount),prior,Read.read_exact(tree,index),
        include(base,amount,index,prior,coeff_ok(~base,tree,index,ready),prior_ok))
    case 1n++k:
      -table = View.build(Digits.Number,tree)
      +amount = Sum.coefficient(tree,index)
      use_read(base,1n+k,index,Array.get(Digits.Number,table,U32.from_nat(index)),(table,amount),prior,Read.read_exact(tree,index),
        terms(~base,k,1n+index,tree,Merge.include(amount,index,prior),ready,
          include(base,amount,index,prior,coeff_ok(~base,tree,index,ready),prior_ok)))

def finish(~base: Nat,+remaining: Nat,+cap: Nat,+peak: Merge.Sizes,-table: Array<Digits.Number>,
  ready: Lower.Table(~base,table),view: View.Snapshot(Digits.Number,table)) ->
  Fold.Ready(base,Merge.finish(Merge.Running{remaining,Merge.Last{table}},cap,peak)):
  (+tree,+same) = view
  -copy = View.build(Digits.Number,tree)
  %same : Fold.Ready(base,Merge.finish(Merge.Running{remaining,Merge.Last{_}},cap,peak))
  terms(~base,Nat.sub(Upper.spectrum_slots(cap),1n),0n,tree,[],
    ArrayProof.rewrite_table(~Digits.Number,~Lower.Digit(~base),0n,table,copy,Equal.sym(Array<Digits.Number>,copy,table,same),ready),Unit{})

def Laws.codec_roof_finished_histogram_normal(base,remaining,cap,peak,histogram,ready):
  finish(~base,remaining,cap,peak,histogram,ready,View.snapshot(Digits.Number,histogram))

def finish_normal(~base: Nat,+limit: Nat,+cap: Nat,+peak: Merge.Sizes,state: Merge.Metered,ready: Laws.MeteredNormal(~base,limit,state)) ->
  Fold.Ready(base,Merge.finish(state,cap,peak)):
  match state:
    case Merge.Running{remaining,Merge.Last{histogram}}:
      Laws.codec_roof_finished_histogram_normal(~base,remaining,cap,peak,histogram,ready)
    case Merge.Running{_,Merge.More{_}}: Unit{}
    case Merge.Full{_,_}: Unit{}
    case Merge.FuelOut{_}: Unit{}

def finish_view(~base: Nat,~merge: Bins.Each(~base,~Weights.native_add),~add: Lower.Added(~base,~Digits.add),
  ~project: Upper.Cursor -> Merge.Key,+depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,
  +limit: Nat,+options: +List<Upper.Byte>,+shapes: +List<Game.Shape>,-table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,
  +fuel: Nat,+peak: Merge.Sizes,scope: {Nat.is_le(depth,31n) == True{} : Bool},bounded: {Upper.bytes_bounded(options) == True{} : Bool},
  prior: Laws.LayerNormal(~base,limit,Merge.Layer{table,sizes,span}),view: View.Snapshot(Merge.Slot,table)) ->
  Fold.Ready(base,Merge.finish(Merge.scan_layer(~Weights.add,~project,Merge.layout_limited(depth,allowance),
    options,shapes,cap,border,Merge.Layer{table,sizes,span},fuel,Schedule.terminal_target(cap)),cap,peak)):
  (+tree,+same) = view
  +plan = Merge.layout_limited(depth,allowance)
  %same : Fold.Ready(base,Merge.finish(Merge.scan_layer(~Weights.add,~project,plan,
    options,shapes,cap,border,Merge.Layer{_,sizes,span},fuel,Schedule.terminal_target(cap)),cap,peak))
  finish_normal(~base,Nat.add(limit,7n),cap,peak,
    Merge.scan_layer(~Weights.add,~project,plan,options,shapes,cap,border,Merge.Layer{View.build(Merge.Slot,tree),sizes,span},fuel,Schedule.terminal_target(cap)),
    Laws.codec_roof_grouped_scan_digits_normal(~base,~merge,~add,~project,Merge.Layer{View.build(Merge.Slot,tree),sizes,span},
      options,depth,allowance,shapes,cap,border,fuel,limit,Schedule.terminal_target(cap),scope,Bytes.codec_roof_schedule_bytes_fit(options,bounded),
      ArrayProof.rewrite_table(~Merge.Slot,~Layer.slot_checked(~Laws.digit_bins(~base)),limit,table,View.build(Merge.Slot,tree),
        Equal.sym(Array<Merge.Slot>,View.build(Merge.Slot,tree),table,same),prior),
      LowerProof.zeroes(~base,Pack.slot_depth(Upper.spectrum_slots(cap)))))

def finish_scan(~base: Nat,~merge: Bins.Each(~base,~Weights.native_add),~add: Lower.Added(~base,~Digits.add),
  ~project: Upper.Cursor -> Merge.Key,+depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,
  +limit: Nat,+options: +List<Upper.Byte>,+shapes: +List<Game.Shape>,source: Merge.Layer,+fuel: Nat,+peak: Merge.Sizes,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},bounded: {Upper.bytes_bounded(options) == True{} : Bool},
  prior: Laws.LayerNormal(~base,limit,source)) ->
  Fold.Ready(base,Merge.finish(Merge.scan_layer(~Weights.add,~project,Merge.layout_limited(depth,allowance),
    options,shapes,cap,border,source,fuel,Schedule.terminal_target(cap)),cap,peak)):
  Merge.Layer{table,sizes,span} = source
  finish_view(~base,~merge,~add,~project,depth,allowance,cap,border,limit,options,shapes,table,sizes,span,fuel,peak,
    scope,bounded,prior,View.snapshot(Merge.Slot,table))

def finish_stage(~base: Nat,~merge: Bins.Each(~base,~Weights.native_add),~add: Lower.Added(~base,~Digits.add),
  ~project: Upper.Cursor -> Merge.Key,+depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool}) ->
  Schedule.FinalChecked(~Laws.digit_bins(~base),~project,~Fold.Ready(base),depth,allowance,cap,border):
  limit => options => shapes => source => fuel => peak => bounded => _ => prior =>
    finish_scan(~base,~merge,~add,~project,depth,allowance,cap,border,limit,options,shapes,source,fuel,peak,scope,bounded,prior)

def Laws.codec_roof_native_masked_spectrum_normal(base,merge,add,fixed,ones,zeros,depth,allowance,cap,fuel,plans,border,width,depth_ok,one):
  +plan = Merge.layout_limited(depth,allowance)
  +key = Merge.relaxed_key(Upper.initial())
  Schedule.codec_roof_schedule_checked(~Laws.digit_bins(~base),~Laws.digit_histogram(~base),~Merge.relaxed_key,~Fold.Ready(base),
    ~advance_digits(~base,~merge,~add,~Merge.relaxed_key),~(_ => _ => Unit{}),Upper.stages(Bound.columns(fixed,ones,zeros),plans),
    depth,allowance,cap,border,0n,Merge.seeded_layer(plan,key),fuel,Merge.Size{1n,1n},depth_ok,
    Bytes.codec_roof_masked_schedule_bytes_bounded(fixed,ones,zeros,plans),Budget.masked_budget(fixed,ones,zeros,plans,width),
    Layer.codec_roof_seeded_checked(~Laws.digit_bins(~base),plan,key,0n,((one,(0n,{==})),Unit{})),
    finish_stage(~base,~merge,~add,~Merge.relaxed_key,depth,allowance,cap,border,depth_ok))
