import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRowSweep.bend as Sweep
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

def Laws.codec_roof_emit_digits_normal(base,merge,add,target,depth,allowance,shapes,cap,border,key,bins,extra,odd,fuel,scope,before,digits):
  match target:
    case Merge.More{layer}:
      Layer.codec_roof_shifted_offer_checked(~Laws.digit_bins(~base),~Laws.digit_histogram(~base),~Weights.add,
        Weights.shift(bins,extra,odd,cap),depth,allowance,0n,fuel,key,layer,scope,before,
        Bins.codec_roof_shifted_digits_normal(base,bins,extra,odd,cap,digits),
        _ => left => right => left_ok => right_ok => Bins.codec_roof_native_bins_normal(~base,~merge,left,right,left_ok,right_ok))
    case Merge.Last{histogram}:
      Laws.codec_roof_terminal_digits_normal(~base,~Digits.add,~add,Upper.terminal(Merge.cursor(key),cap,border),bins,extra,odd,cap,histogram,digits,before)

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
