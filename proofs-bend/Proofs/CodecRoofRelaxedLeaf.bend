import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofBandFoldDigits.bend as NormalProof
import ./CodecRoofBandFoldDigitsLaws.bend as Normal
import ./CodecRoofCorrectionLaws.bend as Correction
import ./CodecRoofRelaxedCeiling.bend as CeilingProof
import ./CodecRoofRelaxedCeilingLaws.bend as Ceiling
import ./CodecRoofWeightedPolynomialLaws.bend as Layout
import ./CodecWideSelectLaws.bend as Wide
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

def model_with_slots(+rows: Nat,+width: Nat,+slots: Nat,+fixed: +List<Count.Fixed>,
  same: {1n+Layout.area(rows,width) == slots : Nat}) ->
  {Assembly.assembled_model(rows,width,fixed) ==
    Assembly.sizes(Assembly.assemble(rows,width,slots,fixed,Assembly.Seed{})) : Polynomial.Polynomial}:
  Equal.cong(Nat,Polynomial.Polynomial,n => Assembly.sizes(Assembly.assemble(rows,width,n,fixed,Assembly.Seed{})),
    1n+Layout.area(rows,width),slots,same)

def full_model(+fixed: +List<Count.Fixed>) ->
  {Assembly.assembled_model(12n,10n,fixed) ==
    Assembly.sizes(Assembly.assemble(12n,10n,121n,fixed,Assembly.Seed{})) : Polynomial.Polynomial}:
  model_with_slots(12n,10n,121n,fixed,{==})

def plan_is_raw(+model: Polynomial.Polynomial,+prefix: +List<Bool>,+ones: U32,+zeros: U32,+cap: Nat,+plan: Frontier.Plan) ->
  {Laws.plan_mass(model,prefix,ones,zeros,cap,plan) ==
    Ceiling.raw(model,Upper.masks(10n,prefix),ones,zeros,Rep.checks(plan),cap,Rep.border(plan)) : Nat}:
  {==}

def rebase_count(+before: Polynomial.Polynomial,+after: Polynomial.Polynomial,+prefix: +List<Bool>,
  +ones: U32,+zeros: U32,+cap: Nat,+plan: Frontier.Plan,+count: Nat,
  model: {before == after : Polynomial.Polynomial},same: {count == Laws.plan_mass(before,prefix,ones,zeros,cap,plan) : Nat}) ->
  {count == Ceiling.raw(after,Upper.masks(10n,prefix),ones,zeros,Rep.checks(plan),cap,Rep.border(plan)) : Nat}:
  +measured = Laws.plan_mass(before,prefix,ones,zeros,cap,plan)
  +fixed = Upper.masks(10n,prefix)
  +shapes = Rep.checks(plan)
  +border = Rep.border(plan)
  +old = Ceiling.raw(before,fixed,ones,zeros,shapes,cap,border)
  +new = Ceiling.raw(after,fixed,ones,zeros,shapes,cap,border)
  Equal.trans(Nat,count,measured,new,same,
    Equal.trans(Nat,measured,old,new,plan_is_raw(before,prefix,ones,zeros,cap,plan),
      Equal.cong(Polynomial.Polynomial,Nat,p => Ceiling.raw(p,fixed,ones,zeros,shapes,cap,border),before,after,model)))


def Pack(~base: Nat,~count: Nat) -> Type:
  @+number: Digits.Number -> @+room: Nat -> Sub.Valid(base,room,number) ->
    {Values.value(base,number) == count : Nat} -> Wide.Weight(base,11n,number,count)

def format(~base: Nat,+count: Nat,receipt: Upper.Receipt,
  exact: Laws.Value(~Values.value(base),count,receipt),normalized: Normal.Output(base,receipt),pack: Pack(~base,~count)) ->
  Correction.Sound(base,count,receipt):
  match receipt:
    case Upper.Exact{+number}:
      (room,ready) = normalized
      pack(number,room,ready,exact)
    case Upper.Deferred{}: Unit{}
    case Upper.Unsupported{}: Unit{}

def for_native(~prefix: +List<Bool>,+ones: U32,+zeros: U32,+cap: Nat,+plan: Frontier.Plan,+count: Nat,
  measured: {count == Laws.plan_mass(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),prefix,ones,zeros,cap,plan) : Nat}) ->
  Pack(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),~count):
  +fixed = Upper.masks(10n,prefix)
  same = rebase_count(Assembly.assembled_model(12n,10n,fixed),Assembly.sizes(Assembly.assemble(12n,10n,121n,fixed,Assembly.Seed{})),
    prefix,ones,zeros,cap,plan,count,full_model(fixed),measured)
  number => room => ready => exact =>
    Ceiling.codec_roof_native_masked_weight(~prefix,ones,zeros,Rep.checks(plan),cap,Rep.border(plan),count,room,number,same,ready,exact)

def Laws.codec_roof_masked_receipt_canonical(prefix,ones,zeros,cap,plan,count,receipt,measured,exact,normal):
  format(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),count,receipt,exact,normal,
    for_native(~prefix,ones,zeros,cap,plan,count,measured))

def rebase_value(~value: Digits.Number -> Nat,+count: Nat,+expected: Nat,+receipt: Upper.Receipt,
  same: {count == expected : Nat},exact: Laws.Value(~value,expected,receipt)) -> Laws.Value(~value,count,receipt):
  %Equal.sym(Nat,count,expected,same) : Laws.Value(~value,_,receipt)
  exact

def Laws.codec_roof_masked_scan_canonical(add,merge_add,scale,deposit,combine,prefix,ones,zeros,cap,depth,fuel,scope,
  allowed,known,count,measured,normal):
  +base = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +actual = Bound.result(Laws.measure(~prefix,~ones,~zeros,~cap,~depth,~fuel))
  +expected = Laws.plan_mass(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),prefix,ones,zeros,cap,Frontier.compile())
  Laws.codec_roof_masked_receipt_canonical(~prefix,ones,zeros,cap,Frontier.compile(),count,actual,measured,
    rebase_value(~Values.value(base),count,expected,actual,measured,
      Laws.codec_roof_masked_scan_value(~Values.value(base),~add,~merge_add,~scale,~deposit,~combine,~{==},~{==},
        ~prefix,~ones,~zeros,~cap,~depth,~fuel,~scope,allowed,known)),normal)
