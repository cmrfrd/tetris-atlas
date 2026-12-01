import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecArrayUpdate.bend as View
import ./CodecRoofTermsLaws.bend as Terms

# 184. Paired shape of a completed native roof spectrum

def Shape(+cap: Nat,spectrum: Merge.Spectrum) -> Type:
  match spectrum:
    case Merge.Cutoff{_,_}: Unit
    case Merge.Closed{terms,_,_}:
      Sigma<&1,&1,View.Tree<Digits.Number>,tree =>
        {terms == Terms.paired_terms(1n+Terms.max_holes(cap),tree,0n,[]) : +List<Band.Upper>}>

# Guarantees: every completed scheduler result consists of exactly the paired terms of its terminal histogram.
# Why it matters: the weighted agreement proof can use the actual production spectrum, including on paths with many intermediate layers.
law codec_roof_scheduler_spectrum_shape:
  for ~scan: Merge.StageScan()
  for ~project: Upper.Cursor -> Merge.Key
  for +columns: +List<+List<Upper.Byte>>
  for +plan: Merge.Layout
  for +cap: Nat
  for +fuel: Nat
  for compiled: Frontier.Plan
  Shape(cap,Merge.begin(~scan,~project,columns,plan,cap,fuel,compiled))
