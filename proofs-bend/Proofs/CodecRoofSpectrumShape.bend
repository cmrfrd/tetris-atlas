import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecPacked.bend as Packed
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecArrayUpdate.bend as View
import ./CodecRoofTerms.bend as TermProof
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofSpectrumShapeLaws.bend as Laws

def from_finish(+cap: Nat,-spectrum: Merge.Spectrum,+tree: View.Tree<Digits.Number>,+remaining: Nat,+peak: Merge.Sizes,
  same: {spectrum == Merge.Closed{Terms.paired_terms(1n+Terms.max_holes(cap),tree,0n,[]),remaining,peak} : Merge.Spectrum}) ->
  Laws.Shape(cap,spectrum):
  %Equal.sym(Merge.Spectrum,spectrum,Merge.Closed{Terms.paired_terms(1n+Terms.max_holes(cap),tree,0n,[]),remaining,peak},same) :
    Laws.Shape(cap,_)
  (tree,{==})

def closed(-table: Array<Digits.Number>,+cap: Nat,+remaining: Nat,+peak: Merge.Sizes,
  checked: Terms.FinishView(table,cap,remaining,peak)) ->
  Laws.Shape(cap,Merge.finish(Merge.Running{remaining,Merge.Last{table}},cap,peak)):
  (+tree,(_,same)) = checked
  from_finish(cap,Merge.finish(Merge.Running{remaining,Merge.Last{table}},cap,peak),tree,remaining,peak,same)

def finish(state: Merge.Metered,+cap: Nat,+peak: Merge.Sizes) -> Laws.Shape(cap,Merge.finish(state,cap,peak)):
  match state:
    case Merge.Running{+remaining,Merge.Last{table}}: closed(table,cap,remaining,peak,Terms.codec_roof_finish_pairs_exact(table,cap,remaining,peak))
    case Merge.Running{_,Merge.More{_}}: Unit{}
    case Merge.Full{_,_}: Unit{}
    case Merge.FuelOut{_}: Unit{}

def continue_shape(+cap: Nat,state: Merge.Metered,+peak: Merge.Sizes,-next: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum,
  proved: @layer: Merge.Layer -> @remaining: Nat -> @width: Merge.Sizes -> Laws.Shape(cap,next(layer,remaining,width))) ->
  Laws.Shape(cap,Merge.continue_step(state,peak,next)):
  match state:
    case Merge.Running{remaining,Merge.More{Merge.Layer{slots,+sizes,span}}}:
      proved(Merge.Layer{slots,sizes,span},remaining,Merge.max_sizes(peak,sizes))
    case Merge.Running{_,Merge.Last{_}}: Unit{}
    case Merge.Full{_,_}: Unit{}
    case Merge.FuelOut{_}: Unit{}

def layers(~scan: Merge.StageScan(),schedule: +List<Upper.Stage>,+plan: Merge.Layout,+cap: Nat,+border: Frontier.Border,
  source: Merge.Layer,remaining: Nat,+peak: Merge.Sizes) ->
  Laws.Shape(cap,Merge.layers(~scan,schedule,plan,cap,border,source,remaining,peak)):
  match schedule:
    case Nil{}: Unit{}
    case Con{Upper.Stage{options,shapes},Nil{}}:
      finish(scan(plan,options,shapes,cap,border,source,remaining,
        Merge.Last{Array.new(Digits.Number,Packed.slot_depth(Upper.spectrum_slots(cap)),Digits.NumberZero{})}),cap,peak)
    case Con{Upper.Stage{options,shapes},Con{+next,+rest}}:
      continue_shape(cap,scan(plan,options,shapes,cap,border,source,remaining,Merge.More{Merge.fresh(plan)}),peak,
        layer => fuel => width => Merge.layers(~scan,Con{next,rest},plan,cap,border,layer,fuel,width),
        layer => fuel => width => layers(~scan,Con{next,rest},plan,cap,border,layer,fuel,width))

def Laws.codec_roof_scheduler_spectrum_shape(scan,project,columns,plan,cap,fuel,compiled):
  Frontier.Plan{checks,border} = compiled
  layers(~scan,Upper.stages(columns,checks),plan,cap,border,Merge.seeded_layer(plan,project(Upper.initial())),fuel,Merge.Size{1n,1n})
