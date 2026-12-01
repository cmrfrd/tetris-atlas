import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecRoofDot.bend as Dot
import ./CodecRoofLayoutWeight.bend as LayoutProof
import ./CodecRoofLayoutWeightLaws.bend as Layout
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofScheduleBytes.bend as BytesProof
import ./CodecRoofScheduleBytesLaws.bend as Bytes
import ./CodecRoofStageBudget.bend as Fit
import ./CodecRoofUpperWords.bend as WordsProof
import ./CodecRoofUpperWordsLaws.bend as Words
import ./CodecRoofCanonicalWeight.bend as HistogramProof
import ./CodecRoofCanonicalWeightLaws.bend as Histogram
import ./CodecRoofCorrectionCountLaws.bend as Schedule
import ./CodecRoofCanonicalReadoutLaws.bend as Laws

def enumerated(+scan: Histogram.Scan,+holes: Nat,+odd: Bool) -> Nat:
  Histogram.Scan{Histogram.Leaf{_,cap,border,cursor},stages,options} = scan
  List.length(&2,Words.Layout(),Words.enumerate(stages,options,cursor,Histogram.query(cap,border,holes,odd)))

def counts_layouts(+scan: Histogram.Scan,+h: Nat,+odd: Bool) ->
  {enumerated(scan,h,odd) == Histogram.count(scan,h,odd) : Nat}:
  match scan:
    case Histogram.Scan{Histogram.Leaf{_,+cap,+border,+cursor},+stages,+options}:
      Words.codec_roof_upper_enumeration_length(stages,options,cursor,Histogram.query(cap,border,h,odd))

def census(+model: Polynomial.Polynomial,+prefix: +List<Bool>,+cap: Nat,plan: Frontier.Plan) -> Histogram.Scan:
  Frontier.Plan{+shapes,border} = plan
  +stages = Upper.stages(Upper.columns(Upper.masks(10n,prefix)),shapes)
  Histogram.Scan{Histogram.Leaf{model,cap,border,Upper.initial()},stages,Upper.head_options(stages)}

def exact_schedule(+model: Polynomial.Polynomial,+prefix: +List<Bool>,+cap: Nat,plan: Frontier.Plan) ->
  {Dot.dot(~Histogram.Scan,~enumerated,~Histogram.scan_weight,census(model,prefix,cap,plan),1n+Nat.min(70n,cap)) ==
    Schedule.weighted_schedule(model,cap,plan,Upper.masks(10n,prefix)) : Nat}:
  match plan:
    case Frontier.Plan{+shapes,+border}:
      +stages = Upper.stages(Upper.columns(Upper.masks(10n,prefix)),shapes)
      +scan : Histogram.Scan = Histogram.Scan{Histogram.Leaf{model,cap,border,Upper.initial()},stages,Upper.head_options(stages)}
      +size : Nat = 1n+Nat.min(70n,cap)
      Equal.trans(Nat,Dot.dot(~Histogram.Scan,~enumerated,~Histogram.scan_weight,scan,size),Histogram.total(scan,size),
        Schedule.weighted_schedule(model,cap,plan,Upper.masks(10n,prefix)),
        Dot.congruent(~Histogram.Scan,~enumerated,~Histogram.count,~Histogram.scan_weight,~counts_layouts,scan,size),
        Histogram.codec_roof_canonical_histogram_weight_exact(model,cap,border,stages,Fit.prefix_budget(prefix,shapes),Bytes.codec_roof_prefix_schedule_bytes_bounded(prefix,shapes)))

def readout_matches(+model: Polynomial.Polynomial,+prefix: +List<Bool>,+cap: Nat,count: Nat,+h: Nat,+prior: Nat) ->
  {Layout.layout_total(prefix,model,120n,cap,2n,count,h,prior) ==
    Dot.readout(~Histogram.Scan,~enumerated,~Histogram.scan_weight,census(model,prefix,cap,Frontier.compile()),count,h,prior) : Nat}:
  match count:
    case 0n: {==}
    case 1n++k: readout_matches(model,prefix,cap,k,1n+h,
      Layout.add_layouts(prefix,model,120n,cap,2n,h,True{},Layout.add_layouts(prefix,model,120n,cap,2n,h,False{},prior)))

def Laws.codec_roof_canonical_layout_weight_exact(model,prefix,cap):
  +size : Nat = 1n+Nat.min(70n,cap)
  +scan = census(model,prefix,cap,Frontier.compile())
  +a = Dot.readout(~Histogram.Scan,~enumerated,~Histogram.scan_weight,scan,size,0n,0n)
  +b = Dot.dot(~Histogram.Scan,~enumerated,~Histogram.scan_weight,scan,Nat.add(size,0n))
  +c = Dot.dot(~Histogram.Scan,~enumerated,~Histogram.scan_weight,scan,size)
  +target = Schedule.weighted_schedule(model,cap,Frontier.compile(),Upper.masks(10n,prefix))
  Equal.trans(Nat,Layout.layout_total(prefix,model,120n,cap,2n,size,0n,0n),a,target,readout_matches(model,prefix,cap,size,0n,0n),
    Equal.trans(Nat,a,b,target,Dot.readout_exact(~Histogram.Scan,~enumerated,~Histogram.scan_weight,scan,size,0n,0n,{==}),
      Equal.trans(Nat,b,c,target,
        Equal.cong(Nat,Nat,n => Dot.dot(~Histogram.Scan,~enumerated,~Histogram.scan_weight,scan,n),Nat.add(size,0n),size,A.add_zero(size)),
        exact_schedule(model,prefix,cap,Frontier.compile()))))
