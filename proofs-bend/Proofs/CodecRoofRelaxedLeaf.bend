import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofRelaxedEmpty.bend as EmptyOptions
import ./CodecRoofRelaxedLeafLaws.bend as Laws
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRelaxedReceipt.bend as ReceiptProof
import ./CodecRoofRelaxedReceiptLaws.bend as Receipt
import ./CodecRoofRepresentativeLaws.bend as Rep
import ./CodecRoofRowPartitionLaws.bend as Row

def from_report(~digits: Digits.Number -> Nat,+expected: Nat,+receipt: Upper.Receipt,+work: Nat,+peak: Merge.Sizes,+report: Merge.Report,
  same: {report == Merge.Report{receipt,work,peak} : Merge.Report},
  known: Laws.Value(~digits,expected,receipt)) ->
  Laws.Value(~digits,expected,Bound.result(report)):
  %Equal.cong(Merge.Report,Upper.Receipt,Bound.result,Merge.Report{receipt,work,peak},report,
    Equal.sym(Merge.Report,report,Merge.Report{receipt,work,peak},same)) : Laws.Value(~digits,expected,_)
  known

def counted(~digits: Digits.Number -> Nat,+expected: Nat,+fuel: Nat,spectrum: Merge.Spectrum,+report: Merge.Report,
  exact: Budget.Counted(~digits,expected,fuel,spectrum,report)) ->
  Laws.Value(~digits,expected,Bound.result(report)):
  match spectrum:
    case Merge.Cutoff{+remaining,+peak}:
      from_report(~digits,expected,Upper.Deferred{},Nat.sub(fuel,remaining),peak,report,exact,Unit{})
    case Merge.Closed{_,+remaining,+peak}:
      (+number,(same,known)) = exact
      from_report(~digits,expected,Upper.Exact{number},Nat.sub(fuel,remaining),peak,report,same,known)

def absent_mass(+model: Polynomial.Polynomial,+prefix: +List<Bool>,+ones: U32,+zeros: U32,+cap: Nat,
  absent: {Receipt.allows(prefix,ones,zeros) == False{} : Bool}) ->
  {Laws.plan_mass(model,prefix,ones,zeros,cap,Frontier.compile()) == 0n : Nat}:
  +plan = Frontier.compile()
  +schedule = Receipt.schedule(Upper.masks(10n,prefix),ones,zeros,Rep.checks(plan))
  +query : Relaxed.Query = Relaxed.Query{model,cap,Rep.border(plan)}
  Equal.cong(+List<Row.Entry>,Nat,Relaxed.mass,Relaxed.from_stages(query,schedule),[],
    EmptyOptions.masked(prefix,ones,zeros,Rep.checks(plan),query,{==},absent))

def zero_scan(~prefix: +List<Bool>,~ones: U32,~zeros: U32,~cap: Nat,~depth: Nat,~fuel: Nat,
  absent: {Receipt.allows(prefix,ones,zeros) == False{} : Bool}) ->
  {Laws.measure(~prefix,~ones,~zeros,~cap,~depth,~fuel) == Merge.Report{Upper.Exact{Digits.NumberZero{}},0n,Merge.Size{0n,0n}} : Merge.Report}:
  +key = Relaxed.full_height(cap)
  +fixed = Upper.masks(10n,prefix)
  +options = Bound.columns(fixed,ones,zeros)
  Equal.cong(Bool,Merge.Report,legal => Bound.scan(legal,key,fixed,options,depth,cap,fuel),Receipt.allows(prefix,ones,zeros),False{},absent)

def Laws.codec_roof_masked_scan_value(value,add,merge_add,scale,deposit,combine,zero,one,prefix,ones,zeros,cap,depth,fuel,scope,allowed,known):
  match allowed:
    case False{}:
      +model = Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix))
      +report = Laws.measure(~prefix,~ones,~zeros,~cap,~depth,~fuel)
      +expected = Laws.plan_mass(model,prefix,ones,zeros,cap,Frontier.compile())
      from_report(~value,expected,Upper.Exact{Digits.NumberZero{}},0n,Merge.Size{0n,0n},report,
        zero_scan(~prefix,~ones,~zeros,~cap,~depth,~fuel,known),
        Equal.trans(Nat,value(Digits.NumberZero{}),0n,expected,zero,Equal.sym(Nat,expected,0n,absent_mass(model,prefix,ones,zeros,cap,known))))
    case True{}:
      +fixed = Upper.masks(10n,prefix)
      +model = Assembly.assembled_model(12n,10n,fixed)
      +result = Receipt.spectrum(fixed,ones,zeros,depth,2097152n,cap,fuel,Frontier.compile())
      counted(~value,Laws.plan_mass(model,prefix,ones,zeros,cap,Frontier.compile()),fuel,result,Laws.measure(~prefix,~ones,~zeros,~cap,~depth,~fuel),
        Receipt.codec_roof_native_masked_measure_receipt(~value,~add,~merge_add,~scale,~deposit,~combine,
          ~prefix,~ones,~zeros,~cap,~depth,~fuel,~scope,~zero,~one,known))
